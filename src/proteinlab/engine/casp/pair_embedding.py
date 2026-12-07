"""Build local backbone frames from weighted inferred pair geometry only."""

from math import pi

import numpy as np

from proteinlab.engine.casp.orientation import SparseOrientation
from proteinlab.engine.casp.pair_geometry import DISTANCE_CENTERS
from proteinlab.engine.casp.parallel_coordinates import ParallelBackbone
from proteinlab.engine.geometry import extract_torsions
from proteinlab.engine.moves import TRANS_PROLINE_PHI

MAX_ROUNDS = 48
MIN_MASS = 0.65


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def basis(u, v):
    u = unit(u)
    v = unit(v - np.sum(u * v, axis=-1, keepdims=True) * u)
    return np.stack((u, v, np.cross(u, v)), axis=-1)


def cb_embedding(dist, naive_cb, checkpoint):
    p = (dist[:, :, 1:].astype(float) + dist[:, :, 1:].transpose(1, 0, 2)) / 2
    mass = p.sum(axis=-1)
    total = np.maximum(mass, 1e-12)
    expected = p @ DISTANCE_CENTERS / total
    variance = np.maximum(0, p @ DISTANCE_CENTERS**2 / total - expected**2)
    weight = np.where(mass >= MIN_MASS, mass / (variance + 0.25), 0)
    n = len(dist)
    diagonal = np.arange(n)
    np.fill_diagonal(weight, 0)
    np.fill_diagonal(expected, 0)
    k = diagonal[:-1]
    absent = weight[k, k + 1] == 0
    k = k[absent]
    naive = np.linalg.norm(naive_cb[1:] - naive_cb[:-1], axis=1)
    weight[k, k + 1] = weight[k + 1, k] = 0.2
    expected[k, k + 1] = expected[k + 1, k] = naive[k]
    completion = np.where(weight > 0, expected, np.inf)
    np.fill_diagonal(completion, 0)
    for row in diagonal:
        completion = np.minimum(completion, completion[:, row, None] + completion[None, row, :])
    squared = completion**2
    mean = squared.mean(axis=0)
    gram = -0.5 * (squared - mean[:, None] - mean[None, :] + mean.mean())
    values, axes = np.linalg.eigh(gram)
    order = np.argsort(values)[-3:][::-1]
    xyz = axes[:, order] * np.sqrt(np.maximum(values[order], 0.0))
    lap = np.diag(weight.sum(axis=1)) - weight
    solve = np.linalg.pinv(lap, hermitian=True)
    measurements = []
    for _ in range(MAX_ROUNDS + 1):
        checkpoint()
        distance = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
        loss = float(0.5 * np.sum(weight * (distance - expected) ** 2))
        measurements.append(loss)
        if len(measurements) > MAX_ROUNDS:
            break
        bb = (weight * expected) / np.maximum(distance, 1e-12)
        rhs = bb.sum(axis=1)[:, None] * xyz - bb @ xyz
        xyz = solve @ rhs
    if not np.isfinite(xyz).all() or np.any(np.diff(measurements) > 1e-7):
        raise ValueError("Pair embedding did not produce stable coordinates")
    return xyz, weight, measurements


def reconstruct(beta, phi, theta, weight, canonical_bb, canonical_cb):
    d = unit(beta[None, :, :] - beta[:, None, :])
    density = phi[..., 1:].astype(float)
    mass = density.sum(axis=-1)
    targets = density @ np.cos((np.arange(12) + 0.5) * pi / 12) / np.maximum(mass, 1e-12)
    # Each confident polar head fixes one direction cosine of the Cα–Cβ bond.
    w = weight * np.where(mass >= 0.55, mass, 0)
    matrix = np.einsum("ij,ija,ijb->iab", w, d, d)
    rhs = np.einsum("ij,ij,ija->ia", w, targets, d)
    direction = np.linalg.solve(matrix + 0.01 * np.eye(3), rhs[:, :, None])[:, :, 0]
    if np.any(np.linalg.norm(direction, axis=-1) < 1e-8):
        raise ValueError("Insufficient polar support to reconstruct local backbone frames")
    direction = unit(direction)
    ca = (
        beta + np.linalg.norm(canonical_cb - canonical_bb[:, 1], axis=-1, keepdims=True) * direction
    )
    u = -direction
    rad = unit(d - np.einsum("ija,ia->ij", d, u)[:, :, None] * u[:, None, :])
    density = theta[..., 1:].astype(float)
    knots = -pi + (np.arange(24) + 0.5) * pi / 12
    cosine = density @ np.cos(knots)
    sine = density @ np.sin(knots)
    projected = cosine[:, :, None] * rad - sine[:, :, None] * np.cross(u[:, None, :], rad)
    n_direction = np.einsum("ij,ija->ia", weight, projected)
    # If a sparse frame is nearly rank-deficient, pick its local chain direction.
    chain = np.vstack((beta[1:] - beta[:-1], beta[-1] - beta[-2]))
    weak = np.linalg.norm(n_direction, axis=-1) < 1e-6
    n_direction[weak] = chain[weak]
    projected_direction = n_direction - np.sum(u * n_direction, axis=-1, keepdims=True) * u
    if np.any(np.linalg.norm(projected_direction, axis=-1) < 1e-8):
        raise ValueError("Insufficient azimuthal support to reconstruct local backbone frames")
    placed_frame = basis(u, n_direction)
    local = basis(canonical_cb - canonical_bb[:, 1], canonical_bb[:, 0] - canonical_bb[:, 1])
    placed = ca[:, None, :] + (
        canonical_bb - canonical_bb[:, 1, None]
    ) @ local @ placed_frame.transpose(0, 2, 1)
    return placed


def torsions_from_local_shape(sequence, points):
    angles = extract_torsions(points)
    result = np.array([(p or 0.0, q or 0.0) for p, q in zip(angles.phi, angles.psi, strict=True)])
    for i, letter in enumerate(sequence):
        if letter == "P" and i:
            result[i, 0] = TRANS_PROLINE_PHI
    return result


def trans_bridge_shape(local: np.ndarray, canonical: np.ndarray) -> np.ndarray:
    """Place ideal trans peptide planes along the inferred adjacent Cα directions."""
    canonical_axes = unit(canonical[1:, 1] - canonical[:-1, 1])
    canonical_midpoints = (canonical[1:, 1] + canonical[:-1, 1]) / 2
    canonical_c = canonical[:-1, 2] - canonical_midpoints
    canonical_n = canonical[1:, 0] - canonical_midpoints
    c_axial = np.sum(canonical_c * canonical_axes, axis=-1, keepdims=True)
    n_axial = np.sum(canonical_n * canonical_axes, axis=-1, keepdims=True)
    canonical_radial = unit(canonical_c - c_axial * canonical_axes)
    c_radial = np.sum(canonical_c * canonical_radial, axis=-1, keepdims=True)
    n_radial = np.sum(canonical_n * canonical_radial, axis=-1, keepdims=True)

    displacement = local[1:, 1] - local[:-1, 1]
    axes = unit(displacement)
    midpoints = (local[1:, 1] + local[:-1, 1]) / 2
    # Both learned endpoints vote for a single rotation around the new peptide axis.
    radial = c_radial * (local[:-1, 2] - midpoints) + n_radial * (local[1:, 0] - midpoints)
    radial -= np.sum(radial * axes, axis=-1, keepdims=True) * axes
    valid = (np.linalg.norm(radial, axis=-1) > 1e-10) & (
        np.linalg.norm(displacement, axis=-1) > 1e-10
    )
    radial = unit(radial)
    result = local.copy()
    result[:-1, 2][valid] = (midpoints + c_axial * axes + c_radial * radial)[valid]
    result[1:, 0][valid] = (midpoints + n_axial * axes + n_radial * radial)[valid]
    return result


def assemble(guide, checkpoint, charge_stress):
    builder = ParallelBackbone(guide.sequence)
    plane = SparseOrientation(guide.sequence, guide.pairs, **guide.angular_distributions)
    can = builder.coordinates(builder.extended[None])[0]
    cb = plane.beta_coordinates(can)[0][0]
    positions, weight, stress = cb_embedding(guide.distance_distributions, cb, charge_stress)
    phi, theta = (guide.angular_distributions[name] for name in ("phi", "theta"))
    candidates = []
    for mirror in (False, True):
        beta = positions.copy()
        if mirror:
            beta[:, 0] *= -1
        checkpoint()
        try:
            local = reconstruct(beta, phi, theta, weight, can[0], cb)
            if not np.isfinite(local).all():
                continue
            angles = torsions_from_local_shape(guide.sequence, local)
        except ValueError:
            continue
        candidates.append((local, angles, mirror))
    return candidates, stress, int(np.count_nonzero(weight) // 2)
