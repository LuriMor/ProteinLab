"""Sparse trRosetta v1 angular likelihoods on original ProteinLab backbones."""

from math import pi

import numpy as np

from proteinlab.engine.contracts import normalize_sequence
from proteinlab.engine.geometry import _template_proxies

CHANNELS = ("omega", "theta_ij", "theta_ji", "phi_ij", "phi_ji")
PERIODIC_BINS = 24
STEP = 2 * pi / PERIODIC_BINS
ORIGIN = np.array([-pi, -pi, -pi, 0, 0], dtype=np.float64) + STEP / 2
SOURCE_EPSILON = 1e-4
GEOMETRY_EPSILON = 1e-12


def _dot(a, b):
    return (a * b).sum(axis=-1)


def _norm(xp, a):
    return xp.sqrt(_dot(a, a))


def _unit(xp, a):
    norm = _norm(xp, a)
    return a / xp.where(norm > GEOMETRY_EPSILON, norm, 1.0)[..., None], norm > GEOMETRY_EPSILON


def _dihedral(xp, a, b, c, d):
    axis, valid_axis = _unit(xp, c - b)
    prev, nxt = a - b, d - c
    left = prev - _dot(prev, axis)[..., None] * axis
    right = nxt - _dot(nxt, axis)[..., None] * axis
    valid = (
        valid_axis & (_norm(xp, left) > GEOMETRY_EPSILON) & (_norm(xp, right) > GEOMETRY_EPSILON)
    )
    angle = xp.arctan2(_dot(xp.cross(axis, left), right), _dot(left, right))
    return angle, valid & xp.isfinite(angle)


def _angle(xp, a, b, c):
    left, right = a - b, c - b
    valid = (_norm(xp, left) > GEOMETRY_EPSILON) & (_norm(xp, right) > GEOMETRY_EPSILON)
    angle = xp.arctan2(_norm(xp, xp.cross(left, right)), _dot(left, right))
    return angle, valid & xp.isfinite(angle)


def _spline_seconds(values):
    """Solve the closed uniform-grid cubic system in unit-bin coordinates."""
    diagonal = np.eye(PERIODIC_BINS)
    matrix = 4 * diagonal + np.roll(diagonal, 1, axis=0) + np.roll(diagonal, -1, axis=0)
    rhs = 6 * (np.roll(values, 1, axis=-1) - 2 * values + np.roll(values, -1, axis=-1))
    seconds = np.linalg.solve(matrix, rhs.reshape(-1, PERIODIC_BINS).T)
    return seconds.T.reshape(values.shape)


def _knots(angular_probabilities):
    p = angular_probabilities[:, 1:]
    return -np.log((p + SOURCE_EPSILON) / (p[:, -1:] + SOURCE_EPSILON))


def local_beta_offsets(sequence):
    """Use CCD Cβ offsets, with alanine as the virtual glycine proxy."""
    return np.stack([_template_proxies("A" if code == "G" else code)[1] for code in sequence])


def beta_coordinates(xp, xyz, offsets):
    """Place the Cβ offsets in a batch of N/Cα/C backbone frames."""
    n, ca, c = (xyz[:, :, index] for index in range(3))
    along, ok_along = _unit(xp, c - ca)
    normal, ok_normal = _unit(xp, xp.cross(along, n - ca))
    across = xp.cross(normal, along)
    cb = (
        ca
        + along * offsets[:, 0, None]
        + across * offsets[:, 1, None]
        + normal * offsets[:, 2, None]
    )
    return cb, ok_along & ok_normal & xp.isfinite(cb).all(axis=-1)


class SparseOrientation:
    """Compile unordered sparse pairs and bind a NumPy or CuPy backend.

    Full model tensors use native [L,L,25], [L,L,25], [L,L,13] shapes for
    omega, theta, phi. Keep i<j once and preserve the directional distributions.
    """

    def __init__(self, sequence, pairs, *, omega, theta, phi, min_mass=0.55, xp=np):
        sequence = normalize_sequence(sequence)
        self.residues = n = len(sequence)
        self.xp = xp
        indices = np.asarray(pairs)
        if not indices.size:
            indices = np.empty((0, 2), dtype=np.intp)
        if (
            indices.ndim != 2
            or indices.shape[1] != 2
            or not np.issubdtype(indices.dtype, np.integer)
        ):
            raise ValueError("Expected integer zero-based sparse pairs [P,2]")
        i, j = indices.T
        if (
            (i < 0).any()
            or (i >= j).any()
            or (j >= n).any()
            or len(np.unique(indices, axis=0)) != len(indices)
        ):
            raise ValueError("Require unique ordered i<j residue pairs")
        if not np.isfinite(min_mass) or not 0 <= min_mass <= 1:
            raise ValueError("Invalid angular confidence cutoff")
        omega, theta, phi = (np.asarray(output, dtype=np.float64) for output in (omega, theta, phi))
        if any(
            output.shape != (n, n, bins) for output, bins in ((omega, 25), (theta, 25), (phi, 13))
        ):
            raise ValueError("Unexpected trRosetta v1 output shape")
        rows = (omega[i, j], theta[i, j], theta[j, i], phi[i, j], phi[j, i])
        if not all(
            np.isfinite(row).all()
            and (row >= 0).all()
            and np.allclose(row.sum(axis=-1), 1, rtol=0, atol=5e-5)
            for row in rows
        ):
            raise ValueError(
                "Each selected trRosetta head must contain finite normalized probabilities"
            )
        values = []
        for channel, row in enumerate(rows):
            k = _knots(row)
            if channel >= 3:
                # Mirror the polar profile across both 0 and pi; never wrap its ends to each other.
                k = np.concatenate((k, k[:, ::-1]), axis=-1)
            values.append(k)
        table = np.stack(values, axis=1)
        self.mass = xp.asarray(np.column_stack([row[:, 1:].sum(axis=-1) for row in rows]))
        self.active = self.mass > min_mass
        self.table = xp.asarray(table)
        self.seconds = xp.asarray(_spline_seconds(table))
        self.origins = xp.asarray(ORIGIN)
        self.local_cb = xp.asarray(local_beta_offsets(sequence))
        self.first, self.second = xp.asarray(i), xp.asarray(j)
        self.pair_rows = xp.arange(len(i))[None, :, None]
        self.channel_rows = xp.arange(len(CHANNELS))[None, None, :]

    def beta_coordinates(self, xyz):
        """Place CCD Cβ and virtual glycine Cβ in the supplied prefix backbone frame."""
        return beta_coordinates(self.xp, xyz, self.local_cb)

    def evaluate_angles(self, angles, valid=None):
        """Interpolate angular likelihoods in [B,P,5] channel order."""
        xp = self.xp
        if angles.ndim != 3 or angles.shape[1:] != self.table.shape[:2]:
            raise ValueError("Expected angle batch [B,P,5]")
        finite = xp.isfinite(angles)
        valid = finite if valid is None else valid & finite
        safe = xp.where(valid, angles, 0)
        pos = xp.remainder((safe - self.origins) / STEP, PERIODIC_BINS)
        left = xp.floor(pos).astype(np.intp) % PERIODIC_BINS
        right = (left + 1) % PERIODIC_BINS
        t = pos - xp.floor(pos)
        u = 1 - t
        y0 = self.table[self.pair_rows, self.channel_rows, left]
        y1 = self.table[self.pair_rows, self.channel_rows, right]
        k0 = self.seconds[self.pair_rows, self.channel_rows, left]
        k1 = self.seconds[self.pair_rows, self.channel_rows, right]
        energy = u * y0 + t * y1 + ((u**3 - u) * k0 + (t**3 - t) * k1) / 6
        return xp.where(self.active, xp.where(valid, energy, xp.inf), 0)

    def evaluate(self, xyz, *, cb=None):
        """Score [B,L,3|4,3] N/Cα/C(/O) with optional supplied [B,L,3] Cβ."""
        if (
            xyz.ndim != 4
            or xyz.shape[1] != self.residues
            or xyz.shape[2] not in (3, 4)
            or xyz.shape[3] != 3
        ):
            raise ValueError("Expected [B,L,3|4,3] N/Cα/C(/O) backbone input")
        xp = self.xp
        if cb is None:
            cb, valid_cb = self.beta_coordinates(xyz)
        else:
            if cb.shape != xyz.shape[:2] + (3,):
                raise ValueError("Supplied Cβ shape does not match the backbone batch")
            valid_cb = xp.isfinite(cb).all(axis=-1)
        i, j = self.first, self.second
        ni, nj = xyz[:, i, 0], xyz[:, j, 0]
        ai, aj = xyz[:, i, 1], xyz[:, j, 1]
        bi, bj = cb[:, i], cb[:, j]
        channels = (
            _dihedral(xp, ai, bi, bj, aj),
            _dihedral(xp, ni, ai, bi, bj),
            _dihedral(xp, nj, aj, bj, bi),
            _angle(xp, ai, bi, bj),
            _angle(xp, aj, bj, bi),
        )
        angles, valid = (
            xp.stack(components, axis=-1) for components in zip(*channels, strict=True)
        )
        valid &= (valid_cb[:, i] & valid_cb[:, j])[..., None]
        return self.evaluate_angles(angles, valid).sum(axis=1).sum(axis=1)
