"""NumPy reverse-mode torques for sparse learned intrachain geometry."""

from dataclasses import dataclass
from math import pi

import numpy as np

from proteinlab.engine.casp.orientation import SparseOrientation
from proteinlab.engine.casp.pair_geometry import DISTANCE_CENTERS
from proteinlab.engine.casp.parallel_coordinates import ParallelBackbone
from proteinlab.engine.casp.steric import StericTopology
from proteinlab.engine.energy_data import score_data
from proteinlab.engine.ramachandran import category_for

EPS = 1e-10
ANGLE_STEP = pi / 12
ANGLE_ORIGIN = np.array([-pi, -pi, -pi, 0, 0]) + ANGLE_STEP / 2


def dot(a, b):
    return (a * b).sum(axis=-1)


def dotcol(a, b):
    return dot(a, b)[:, None]


def dihedral_gradient(a, b, c, d):
    axis0 = c - b
    norm = np.maximum(np.linalg.norm(axis0, axis=-1, keepdims=True), EPS)
    t = axis0 / norm
    u, v = a - b, d - c
    ut, vt = dotcol(u, t), dotcol(v, t)
    l, r = u - ut * t, v - vt * t
    cross = np.cross(t, l)
    x, y = dotcol(l, r), dotcol(cross, r)
    scale = np.maximum(x * x + y * y, EPS)
    gx, gy = -y / scale, x / scale
    gl, gr = gx * r + gy * np.cross(r, t), gx * l + gy * cross
    gt = gy * np.cross(l, r) - u * dotcol(gl, t) - ut * gl - v * dotcol(gr, t) - vt * gr
    gu, gv = gl - dotcol(gl, t) * t, gr - dotcol(gr, t) * t
    gw = (gt - dotcol(gt, t) * t) / norm
    return np.arctan2(y[:, 0], x[:, 0]), (gu, -gu - gw, gw - gv, gv)


def angle_gradient(a, b, c):
    l, r = a - b, c - b
    ln = np.maximum(np.linalg.norm(l, axis=-1, keepdims=True), EPS)
    rn = np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), EPS)
    l, r = l / ln, r / rn
    co = dotcol(l, r)
    si = np.linalg.norm(np.cross(l, r), axis=-1, keepdims=True)
    ga = (co * l - r) / (ln * np.maximum(si, EPS))
    gc = (co * r - l) / (rn * np.maximum(si, EPS))
    return np.arctan2(si[:, 0], co[:, 0]), (ga, -ga - gc, gc)


def angular_energy(angles, values, second):
    pos = (angles - ANGLE_ORIGIN) / ANGLE_STEP % 24
    lo = np.floor(pos).astype(int) % 24
    hi = (lo + 1) % 24
    t = pos - np.floor(pos)
    u = 1 - t
    p = np.arange(len(values))[:, None]
    k = np.arange(5)
    vlo, vhi = values[p, k, lo], values[p, k, hi]
    slo, shi = second[p, k, lo], second[p, k, hi]
    score = u * vlo + t * vhi + ((u**3 - u) * slo + (t**3 - t) * shi) / 6
    deriv = ((vhi - vlo) + ((1 - 3 * u * u) * slo + (3 * t * t - 1) * shi) / 6) / ANGLE_STEP
    return score, deriv


@dataclass(slots=True)
class Outcome:
    valid: bool
    loss: float
    gradient: np.ndarray
    ca: np.ndarray
    wca: float


class TorsionRelax:
    """Joint orientation and distance refinement with a physical clearance barrier."""

    def __init__(self, guide):
        self.sequence = guide.sequence
        self.builder = ParallelBackbone(self.sequence)
        self.guide = guide
        self.angular = SparseOrientation(guide.sequence, guide.pairs, **guide.angular_distributions)
        p, q = guide.pairs.T
        i, j = 5 * p, 5 * q
        self.idx = [
            (i + 1, i + 3, j + 3, j + 1),
            (i, i + 1, i + 3, j + 3),
            (j, j + 1, j + 3, i + 3),
            (i + 1, i + 3, j + 3),
            (j + 1, j + 3, i + 3),
        ]
        self.pair = (i + 3, j + 3)
        self.r, self.a = np.array(
            [
                (i, k)
                for i, c in enumerate(guide.sequence)
                for k in (0, 1)
                if (k == 0 and i and c != "P") or (k == 1 and i + 1 < len(guide.sequence))
            ]
        ).T
        self.origin = 5 * self.r + 1 + self.a
        self.cut = 5 * self.r + 2 + 2 * self.a
        topology = StericTopology.from_parameters(score_data().parameters, len(self.sequence))
        u, v, self.vdw, self.hard = topology.dense_arrays()
        offsets = np.array([0, 1, 2, 4])
        self.shell = (5 * (u // 4) + offsets[u % 4], 5 * (v // 4) + offsets[v % 4])
        self.rama = np.stack(
            [
                score_data().rama_probabilities[category_for(self.sequence, i, pi).value]
                for i in range(1, len(self.sequence) - 1)
            ]
        )

    def _rama(self, angles):
        tables = self.rama
        n = tables.shape[-1]
        scale = n / (2 * pi)
        pos = ((angles[1:-1] + pi) * scale - 0.5) % n
        floor = np.floor(pos)
        i, j = floor.astype(int).T % n
        u, v = (pos - floor).T
        k, l = (i + 1) % n, (j + 1) % n
        rows = np.arange(len(i))
        p00, p10, p01, p11 = (
            tables[rows, i, j],
            tables[rows, k, j],
            tables[rows, i, l],
            tables[rows, k, l],
        )
        p = (1 - u) * (1 - v) * p00 + u * (1 - v) * p10 + (1 - u) * v * p01 + u * v * p11
        peak = tables.max(axis=(1, 2))
        dphi = (1 - v) * (p10 - p00) + v * (p11 - p01)
        dpsi = (1 - u) * (p01 - p00) + u * (p11 - p10)
        deriv = np.zeros_like(angles)
        deriv[1:-1] = -scale * np.stack((dphi, dpsi), axis=1) / p[:, None]
        return -np.log(p / peak).sum(), deriv

    def evaluate(self, angles):
        bb = self.builder.coordinates(angles[None])[0]
        cb, _ = self.angular.beta_coordinates(bb)
        xyz = np.concatenate((bb[0, :, :3], cb[0, :, None], bb[0, :, 3:]), axis=1).reshape(-1, 3)
        deriv = np.zeros_like(xyz)

        u, v = self.pair
        vector = xyz[u] - xyz[v]
        distance = np.maximum(np.linalg.norm(vector, axis=-1), EPS)
        dbins = (distance - DISTANCE_CENTERS[0]) / 0.5
        interp = np.clip(dbins, 0, len(DISTANCE_CENTERS) - 1 - 1e-12)
        lo = interp.astype(int)
        mix = interp - lo
        table = self.guide.distance_table
        rows = np.arange(len(table))
        left, right = table[rows, lo], table[rows, lo + 1]
        dist_score = (1 - mix) * left + mix * right + np.maximum(0, -dbins)
        grad = np.where(
            dbins < 0, -2.0, np.where(dbins >= len(DISTANCE_CENTERS) - 1, 0.0, 2 * (right - left))
        )

        details = [
            kernel(*xyz[np.asarray(inds)])
            for kernel, inds in zip(
                [dihedral_gradient] * 3 + [angle_gradient] * 2, self.idx, strict=True
            )
        ]
        angles_3d = np.stack([x[0] for x in details], axis=1)
        ascore, agrad = angular_energy(angles_3d, self.angular.table, self.angular.seconds)
        ascore *= self.angular.active
        agrad *= self.angular.active
        # Allow the angles to guide contact geometry once the endpoints
        # are spatially close, and softly attract very distant pairs.
        mix = np.clip((distance - 12.0) / 8.0, 0, 1)
        weight = 1 - mix**2 * (3 - 2 * mix)
        dweight = -6 * mix * (1 - mix) / 8
        tail = np.maximum(0, distance - 19.75)
        dist_score += tail**2 / 16
        grad += tail / 8 + dweight * ascore.sum(axis=-1)
        ascore *= weight[:, None]
        agrad *= weight[:, None]
        for k, (indices, (_, gradients)) in enumerate(zip(self.idx, details, strict=True)):
            for index, g in zip(indices, gradients, strict=True):
                np.add.at(deriv, index, agrad[:, k, None] * g)
        contribution = vector * (grad / distance)[:, None]
        np.add.at(deriv, u, contribution)
        np.add.at(deriv, v, -contribution)

        u, v = self.shell
        vector = xyz[u] - xyz[v]
        dr = np.maximum(np.linalg.norm(vector, axis=-1), EPS)
        feasible = np.all(dr >= self.hard)
        barrier = np.maximum(0, self.hard + 0.10 - dr)
        r = np.maximum(self.hard, dr)
        ratio = (self.vdw / r) ** 6
        wca = np.maximum(ratio - 1, 0)
        soft = wca**2 + 64 * barrier**2
        force = np.where(dr >= self.hard, -12 * wca * ratio / r, 0) - 128 * barrier
        active = force != 0
        contribution = vector[active] * (force[active] / dr[active])[:, None]
        np.add.at(deriv, u[active], contribution)
        np.add.at(deriv, v[active], -contribution)

        # A rigid rotation moves a suffix only. Two suffix sums produce its
        # torque around the bond axis without a Cartesian-by-torsion matrix.
        sum_grad = np.cumsum(deriv[::-1], axis=0)[::-1][self.cut]
        torques = np.cumsum(np.cross(xyz, deriv)[::-1], axis=0)[::-1][self.cut]
        origin = xyz[self.origin]
        axis = origin - xyz[self.origin - 1]
        axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
        torsion_gradient = dot(axis, torques - np.cross(origin, sum_grad))
        rama, rgradient = self._rama(angles)
        return Outcome(
            bool(feasible),
            float(dist_score.sum() + ascore.sum() + soft.sum() + rama),
            torsion_gradient + rgradient[self.r, self.a],
            bb[0, :, 1],
            float(np.sum(wca**2)),
        )


def relax_pair_geometry(tune, angles, limit, *, checkpoint, remaining_seconds, on_best=None):
    angles = angles.copy()
    x = angles[tune.r, tune.a].copy()
    result = tune.evaluate(angles)
    best = (result.loss, angles.copy()) if result.valid else (np.inf, None)
    best_result = result if result.valid else None
    calls = 1
    history = []
    while calls < limit and remaining_seconds() > 0:
        checkpoint()
        gradient = result.gradient
        q = gradient.copy()
        products = []
        for position, velocity, inverse in reversed(history):
            amount = inverse * np.dot(position, q)
            products.append(amount)
            q -= amount * velocity
        if history:
            pos, vel, _ = history[-1]
            q *= np.dot(pos, vel) / np.dot(vel, vel)
        for (position, velocity, inverse), amount in zip(history, reversed(products), strict=True):
            q += position * (amount - inverse * np.dot(velocity, q))
        width = np.max(abs(q))
        if width < 1e-8:
            break
        direction = -q * min(1, 0.30 / width)
        slope = np.dot(direction, gradient)
        if slope >= 0:
            break
        power = 1.0
        for _ in range(12):
            checkpoint()
            y = x + power * direction
            angles[tune.r, tune.a] = y
            candidate = tune.evaluate(angles)
            calls += 1
            if candidate.valid and candidate.loss < best[0]:
                best = (candidate.loss, angles.copy())
                best_result = candidate
            accepted = (
                np.isfinite(candidate.loss) and candidate.loss <= result.loss + 1e-4 * power * slope
            )
            if accepted or calls >= limit or remaining_seconds() <= 0:
                break
            power /= 2
        if not accepted:
            break
        step = y - x
        change = candidate.gradient - gradient
        curvature = np.dot(step, change)
        if curvature > 1e-10:
            history.append((step, change, 1 / curvature))
            history = history[-6:]
        x, result = y, candidate
    if on_best is not None and best_result is not None:
        on_best(best_result)
    return best[1], best[0], calls
