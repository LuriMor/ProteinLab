"""Opt-in stock-backbone WCA residuals for full rebuilt connector trials."""

import numpy as np

from proteinlab.engine.energy import MolecularEvaluator
from proteinlab.engine.geometry import BackboneModel


class ConnectorRepulsion:
    """Retain connector-involving and protected prefix/suffix-cross stock pairs.

    On hard-valid models, squared residuals are exactly the retained stock WCA
    pair energies. Constant prefix-prefix/suffix-suffix rows are omitted; their
    score contribution and hard validity remain the caller's responsibility.
    Below each existing covalent hard cutoff, ENERGY continues along its tangent
    and the returned residual is its square root. This proposal objective does
    not weaken the evaluator's hard rejection gate.
    """

    def __init__(self, sequence: str, first: int, attachment: int):
        topology = MolecularEvaluator(sequence)
        if not 0 < first < attachment < len(topology.sequence):
            raise ValueError("Expected ordered internal connector boundaries")
        self.sequence = topology.sequence
        self.first = first
        self.attachment = attachment
        left, right = topology._steric_i, topology._steric_j
        ra, rb = left // 4, right // 4
        connector = ((ra >= first) & (ra < attachment)) | ((rb >= first) & (rb < attachment))
        cross = ((ra < first) & (rb >= attachment)) | ((rb < first) & (ra >= attachment))
        selected = connector | cross
        self._left, self._right = left[selected], right[selected]
        self._minimum = topology._steric_min[selected]
        self._hard_minimum = topology._hard_min[selected]
        self.connector_pair_count = int(np.count_nonzero(connector))
        self.cross_pair_count = int(np.count_nonzero(cross))
        self.pair_count = len(self._left)

    def _radial(self, distances):
        """Return sqrt(pair energy) and derivative with respect to distance."""
        radial = np.maximum(distances, self._hard_minimum)
        ratio = (self._minimum / radial) ** 6
        values = np.maximum(ratio - 1.0, 0.0)
        slopes = np.where(distances < self._minimum, -6 * ratio / radial, 0.0)
        below = distances < self._hard_minimum
        if np.any(below):
            energy_slope = 2 * values[below] * slopes[below]
            energy = values[below] ** 2 + energy_slope * (
                distances[below] - self._hard_minimum[below]
            )
            values[below] = np.sqrt(energy)
            slopes[below] = energy_slope / (2 * values[below])
        return values, slopes

    def residual(self, model: BackboneModel, sites):
        """Return unweighted sqrt(WCA) rows and CSR derivative per radian.

        SciPy is imported only here. Sites retain caller order and must be
        defined eligible φ/ψ within [first,attachment), with Pro φ held. All four
        rebuilt backbone positions enter every trial. Same-residue φ rotates
        C/O; same-residue ψ rotates O; every subsequent atom rotates. Both-moving
        pair distances are exactly invariant for an individual axis.

        Nonpenetrating rows have a zero Jacobian (zero subgradient at the WCA
        minimum). An exactly coincident pair has undefined Cartesian direction
        and raises, despite finite tangent-continued energy.
        """
        from scipy.sparse import csr_matrix

        sites = tuple(sites)
        if model.sequence != self.sequence or model.geometry_library is not None:
            raise ValueError("Connector repulsion requires matching fixed-valence geometry")
        for kind, index in sites:
            if (
                kind not in ("phi", "psi")
                or not self.first <= index < self.attachment
                or getattr(model.torsions, kind)[index] is None
                or (kind == "phi" and self.sequence[index] == "P")
            ):
                raise ValueError("Expected defined non-Pro-phi connector torsion sites")
        xyz = model.coordinates.reshape(-1, 3)
        separation = xyz[self._left] - xyz[self._right]
        distances = np.linalg.norm(separation, axis=1)
        values, slopes = self._radial(distances)
        shape = (self.pair_count, len(sites))
        active = np.flatnonzero(values > 0)
        if not len(active) or not sites:
            return values, csr_matrix(shape)
        if np.any(distances[active] <= 0):
            raise ValueError("Coincident backbone atoms have undefined radial direction")
        indices = np.array([index for _, index in sites])
        phi = np.array([kind == "phi" for kind, _ in sites])
        n, ca, c = np.moveaxis(model.coordinates[indices, :3], 1, 0)
        origins = np.where(phi[:, None], ca, c)
        axes = np.where(phi[:, None], ca - n, c - ca)
        axes /= np.linalg.norm(axes, axis=1)[:, None]

        def moving(atoms):
            residues, names = atoms[:, None] // 4, atoms[:, None] % 4
            same = np.where(phi[None], names >= 2, names == 3)
            return (residues > indices) | ((residues == indices) & same)

        left, right = self._left[active], self._right[active]
        moving_left, moving_right = moving(left), moving(right)
        relative = np.where(
            moving_left[..., None], xyz[left, None] - origins, xyz[right, None] - origins
        )
        velocity = np.cross(axes[None], relative)
        radial_derivative = np.einsum(
            "pd,pqd->pq", separation[active] / distances[active, None], velocity
        )
        sign = moving_left.astype(int) - moving_right.astype(int)
        derivative = slopes[active, None] * radial_derivative * sign
        row, column = np.nonzero(derivative)
        return values, csr_matrix((derivative[row, column], (active[row], column)), shape=shape)
