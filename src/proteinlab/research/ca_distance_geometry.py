"""Generate coarse Cα targets with a bounded Cartesian distance objective."""

from dataclasses import dataclass

import numpy as np


def metric_embedding(distances: np.ndarray) -> np.ndarray:
    """Classical scaling of a complete distance matrix into three dimensions."""
    distances = np.asarray(distances, dtype=float)
    if (
        distances.ndim != 2
        or distances.shape[0] != distances.shape[1]
        or len(distances) < 3
        or not np.isfinite(distances).all()
        or np.any(distances < 0)
        or not np.allclose(distances, distances.T)
        or np.any(np.diag(distances) != 0)
    ):
        raise ValueError("Expected a finite symmetric nonnegative, hollow distance matrix")
    squared = np.square(distances)
    means = squared.mean(axis=0)
    gram = -0.5 * (squared - means[:, None] - means[None] + means.mean())
    values, basis = np.linalg.eigh(gram)
    order = np.argsort(values)[-3:][::-1]
    return basis[:, order] * np.sqrt(np.maximum(values[order], 0.0))


def graph_initializer(links, edges, upper, *, seed):
    """Shortest paths through chain and guide links, then noisy classical scaling."""
    size = len(links) + 1
    rows = np.arange(size - 1)
    metric = np.full((size, size), np.inf)
    np.fill_diagonal(metric, 0.0)
    metric[rows, rows + 1] = metric[rows + 1, rows] = links
    if len(edges):
        left, right = edges.T
        metric[left, right] = metric[right, left] = upper
    for k in range(size):
        metric = np.minimum(metric, metric[:, k, None] + metric[None, k, :])
    coordinates = metric_embedding(metric)
    # A chain-only geodesic graph is collinear. Use a small seeded perturbation
    # to avoid zero out-of-axis gradients, even when guides are supplied.
    coordinates += np.random.default_rng(seed).normal(0.0, 0.25, coordinates.shape)
    return coordinates - coordinates.mean(axis=0)


class CATraceStress:
    """Upper/lower bounds and a broad length-based radius interval, in Å."""

    def __init__(self, links, edges=(), guide_limits=()):
        links = np.asarray(links, dtype=float)
        self.size = len(links) + 1
        if links.ndim != 1 or self.size < 4 or not np.isfinite(links).all() or np.any(links <= 0):
            raise ValueError("Expected at least three positive adjacent Cα lengths")
        self.edges = np.asarray(edges, dtype=np.intp).reshape(-1, 2)
        limits = np.asarray(guide_limits, dtype=float).reshape(-1, 2)
        if (
            len(limits) != len(self.edges)
            or not np.isfinite(limits).all()
            or np.any(limits[:, 0] < 0)
            or np.any(limits[:, 0] > limits[:, 1])
            or np.any(self.edges[:, 0] < 0)
            or np.any(self.edges[:, 1] >= self.size)
            or np.any(self.edges[:, 1] - self.edges[:, 0] < 3)
            or len(np.unique(self.edges, axis=0)) != len(self.edges)
        ):
            raise ValueError("Expected unique ordered guide pairs and valid bounds")
        self.guide_limits = limits
        self.links = links
        left, right = np.triu_indices(self.size, k=1)
        separation = right - left
        adjacent = separation == 1
        second = separation == 2
        lower = np.full(len(separation), 3.4)
        upper = np.full(len(separation), np.inf)
        first_link = links[left[second]]
        second_link = links[left[second] + 1]
        trans = np.isclose(first_link, 3.80389, atol=1e-4) & np.isclose(
            second_link, 3.80389, atol=1e-4
        )
        lower[second] = np.where(trans, 4.55, 3.4)
        upper[second] = np.where(trans, 7.35, first_link + second_link)
        lower[adjacent] = upper[adjacent] = links
        local_weight = np.where(adjacent, 20.0, np.where(second, 4.0, 5.0))
        self.left = np.concatenate((left, self.edges[:, 0]))
        self.right = np.concatenate((right, self.edges[:, 1]))
        self.lower = np.concatenate((lower, limits[:, 0]))
        self.upper = np.concatenate((upper, limits[:, 1]))
        self.weights = np.concatenate((local_weight, np.full(len(limits), 8.0)))
        nominal_radius = 2.4 * self.size**0.38
        self.radius_lower, self.radius_upper = 0.75 * nominal_radius, 1.2 * nominal_radius

    def evaluate(self, coordinates: np.ndarray):
        """Return the squared-bound loss and its analytic Cartesian gradient."""
        pairs = coordinates[self.left] - coordinates[self.right]
        distances = np.linalg.norm(pairs, axis=1)
        residual = distances - np.clip(distances, self.lower, self.upper)
        weighted = self.weights * residual
        slope = np.divide(
            2.0 * weighted, distances, out=np.zeros_like(weighted), where=distances > 0
        )
        gradient = np.stack(
            [
                np.bincount(self.left, weights=slope * axis, minlength=self.size)
                - np.bincount(self.right, weights=slope * axis, minlength=self.size)
                for axis in pairs.T
            ],
            axis=1,
        )
        centered = coordinates - coordinates.mean(axis=0)
        radius = np.linalg.norm(centered) / np.sqrt(self.size)
        excess = radius - np.clip(radius, self.radius_lower, self.radius_upper)
        size_weight = 0.15 * self.size
        if radius:
            gradient += (2.0 * size_weight * excess / (self.size * radius)) * centered
        return float(weighted @ residual + size_weight * excess * excess), gradient


@dataclass(frozen=True, slots=True)
class CATraceSearchResult:
    coordinates: np.ndarray
    stress: tuple[float, ...]
    selected_call: int
    termination: str


def search_trace(stress: CATraceStress, initial: np.ndarray, *, cap: int) -> CATraceSearchResult:
    """Fit one Cartesian initialization, accounting for every objective call."""
    from scipy.optimize import minimize

    if cap < 1 or initial.shape != (stress.size, 3) or not np.isfinite(initial).all():
        raise ValueError("Expected a finite Cα initialization and positive call cap")
    values = []
    best = initial.copy()
    selected = 0

    class Limit(Exception):
        pass

    def score(flat):
        nonlocal best, selected
        if len(values) == cap:
            raise Limit
        xyz = flat.reshape(stress.size, 3)
        value, gradient = stress.evaluate(xyz)
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            raise ValueError("Nonfinite Cartesian objective")
        if not values or value < values[selected]:
            best, selected = xyz.copy(), len(values)
        values.append(value)
        return value, gradient.ravel()

    try:
        result = minimize(
            score,
            initial.ravel(),
            method="L-BFGS-B",
            jac=True,
            options={"maxfun": cap, "maxiter": cap},
        )
        termination = str(result.message)
    except Limit:
        termination = "objective_call_cap"
    return CATraceSearchResult(best - best.mean(axis=0), tuple(values), selected + 1, termination)
