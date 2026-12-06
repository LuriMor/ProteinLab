"""Opt-in exact fixed-heavy steric residuals for rebuilt connector trials.

The parent builder owns trial accounting. This module never builds, optimizes or
scores a model, and introduces no production default or registered score change.
"""

import numpy as np

from proteinlab.engine.atomic import atomic_sites
from proteinlab.engine.geometry import BackboneModel
from proteinlab.research.backbone_clash_repair import MARGIN_ANGSTROM
from proteinlab.research.packable_selection import _fixed_pairs, _template_coordinates


class ConnectorSterics:
    """Fixed N/Cα/C/O/Cβ/OXT pairs involving connector or protected cross-blocks.

    Prefix residues are <first, connector residues are [first,attachment), and
    suffix residues are >=attachment. Prefix-prefix and suffix-suffix distances
    are constant under the supported connector-only φ/ψ changes and are excluded.
    Their existing clashes must still be checked by the caller's chemistry gate.
    """

    def __init__(self, sequence: str, first: int, attachment: int):
        if not 0 < first < attachment < len(sequence):
            raise ValueError("Expected ordered internal connector boundaries")
        self.sequence = sequence
        self.first = first
        self.attachment = attachment
        atoms = atomic_sites(sequence)
        self._residues = np.array([a.residue_index for a in atoms])
        self._names = np.array([a.name for a in atoms])
        left, right, limits = _fixed_pairs(sequence, include_terminal_oxygen=True)
        ra, rb = self._residues[left], self._residues[right]
        connector = ((ra >= first) & (ra < attachment)) | ((rb >= first) & (rb < attachment))
        cross = ((ra < first) & (rb >= attachment)) | ((rb < first) & (ra >= attachment))
        selected = connector | cross
        self._left, self._right = left[selected], right[selected]
        self._limits = limits[selected] + MARGIN_ANGSTROM
        self._connector = connector[selected]
        self.connector_pair_count = int(np.count_nonzero(connector))
        self.cross_pair_count = int(np.count_nonzero(cross))

    def residual(self, model: BackboneModel, sites, *, include_cross: bool = True):
        """Return stable-order residual (Å) and analytic Jacobian (Å/radian).

        `sites` contains ordered ("phi"/"psi", residue) pairs strictly inside the
        connector. Pro φ and undefined terminal torsions cannot be varied. O/Cβ
        follow same-residue φ; O follows same-residue ψ. Terminal OXT follows
        same-residue φ and upstream torsions; terminal ψ is undefined/rejected.
        Coordinates are the existing exact packer template placement, including
        its carbonyl-dependent terminal OXT, never a Cβ proxy approximation.

        Zero-overlap rows have exactly zero derivative, including the hinge's
        chosen zero subgradient. Coincident penetrating atoms have no defined
        distance derivative and raise rather than silently return a fake force.
        """
        sites = tuple(sites)
        if model.sequence != self.sequence or model.geometry_library is not None:
            raise ValueError("Connector sterics requires matching fixed-valence geometry")
        for kind, index in sites:
            if (
                kind not in ("phi", "psi")
                or not self.first <= index < self.attachment
                or getattr(model.torsions, kind)[index] is None
                or (kind == "phi" and self.sequence[index] == "P")
            ):
                raise ValueError("Expected defined non-Pro-phi connector torsion sites")
        mask = slice(None) if include_cross else self._connector
        left, right, limits = self._left[mask], self._right[mask], self._limits[mask]
        xyz = _template_coordinates(model)
        separation = xyz[left] - xyz[right]
        distances = np.linalg.norm(separation, axis=1)
        values = np.maximum(limits - distances, 0.0)
        jacobian = np.zeros((len(values), len(sites)))
        active = np.flatnonzero(values > 0)
        if not len(active) or not sites:
            return values, jacobian
        if np.any(distances[active] <= 0):
            raise ValueError("Coincident fixed-heavy atoms have undefined steric derivative")
        indices = np.array([index for _, index in sites])
        phi = np.array([kind == "phi" for kind, _ in sites])
        n, ca, c = np.moveaxis(model.coordinates[indices, :3], 1, 0)
        origins = np.where(phi[:, None], ca, c)
        axes = np.where(phi[:, None], ca - n, c - ca)
        axes /= np.linalg.norm(axes, axis=1)[:, None]

        def moving(atoms):
            names = self._names[atoms, None]
            same_site = np.where(
                phi[None], np.isin(names, ("C", "O", "CB", "OXT")), np.isin(names, ("O", "OXT"))
            )
            residues = self._residues[atoms, None]
            return (residues > indices) | ((residues == indices) & same_site)

        a, b = left[active], right[active]
        moving_a, moving_b = moving(a), moving(b)
        # If both endpoints rotate about the same axis, their distance is exactly
        # invariant. Evaluate only the one-moving-endpoint torque contribution.
        relative = np.where(moving_a[..., None], xyz[a, None] - origins, xyz[b, None] - origins)
        velocity = np.cross(axes[None], relative)
        slope = np.einsum("pd,pqd->pq", separation[active] / distances[active, None], velocity)
        sign = moving_b.astype(int) - moving_a.astype(int)
        jacobian[active] = slope * sign
        return values, jacobian
