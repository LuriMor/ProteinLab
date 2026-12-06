"""Reference-blind registered strand proposals through a covalently connected linker."""

from dataclasses import dataclass
from math import isfinite, radians
from time import monotonic

import numpy as np

from proteinlab.engine.atomic import atomic_sites
from proteinlab.engine.contracts import ExecutionBudget, ExecutionContext
from proteinlab.engine.geometry import BackboneModel
from proteinlab.engine.sheet_geometry import ACROSS_SHEET_ANGSTROM, ACROSS_SHEET_SD_ANGSTROM
from proteinlab.research.backbone_clash_repair import ClashObjective
from proteinlab.research.packable_selection import _template_coordinates

MINIMUM_SPAN = 6.05
MINIMUM_COSINE = 0.65
MAXIMUM_GAP = 12.0
MINIMUM_SEPARATION = 6
MAXIMUM_DRIFT = 4.0
MAXIMUM_TORSION_STEP = radians(25)


@dataclass(frozen=True, slots=True)
class StrandPair:
    left: int
    right: int
    polarity: int
    bonds: tuple[tuple[int, int], tuple[int, int]]

    @property
    def registers(self) -> tuple[tuple[int, int], ...]:
        return tuple((self.left + step, self.right + self.polarity * step) for step in (-1, 0, 1))


def _bridge_patterns(i: int, j: int, polarity: int):
    # Accepted and donor indices follow the CO→NH convention of DSSP.
    if polarity < 0:
        return (((i, j), (j, i)), ((i - 1, j + 1), (j - 1, i + 1)))
    return (((i - 1, j), (j, i + 1)), ((j - 1, i), (i, j + 1)))


def _legal_patterns(sequence: str, i: int, j: int, polarity: int):
    return tuple(
        phase
        for phase in _bridge_patterns(i, j, polarity)
        if all(donor > 0 and sequence[donor] != "P" for _, donor in phase)
    )


def _phase_loss(coordinates: np.ndarray, bonds) -> float:
    a, d = np.asarray(bonds).T
    oxygen, carbon, nitrogen = coordinates[a, 3], coordinates[a, 2], coordinates[d, 0]
    previous_co = coordinates[d - 1, 2] - coordinates[d - 1, 3]
    hydrogen = nitrogen + previous_co / np.linalg.norm(previous_co, axis=1)[:, None]
    distances = (
        np.linalg.norm(oxygen - hydrogen, axis=1),
        np.linalg.norm(carbon - hydrogen, axis=1),
        np.linalg.norm(oxygen - nitrogen, axis=1),
    )
    return float(
        sum(
            np.mean(((dist - center) / scale) ** 2)
            for dist, center, scale in zip(distances, (1.9, 2.7, 2.9), (0.4, 0.5, 0.5), strict=True)
        )
        / 3
    )


def _precursor_grid(backbones, sequence, excluded):
    base_i, base_j = np.triu_indices(len(sequence) - 2, MINIMUM_SEPARATION)
    i, j = base_i + 1, base_j + 1
    left, right = np.array(
        [
            [bool(_legal_patterns(sequence, a, b, sign)) for a, b in zip(i, j, strict=True)]
            for sign in (-1, 1)
        ]
    )
    ca = backbones[:, :, 1]
    tangent = ca[:, 2:] - ca[:, :-2]
    span = np.linalg.norm(tangent, axis=2)
    norm = span[:, base_i] * span[:, base_j]
    cosine = np.sum(tangent[:, base_i] * tangent[:, base_j], axis=2) / np.maximum(norm, 1e-12)
    polarity = np.where(cosine > 0, 1, -1)
    eligible = (
        (span[:, base_i] >= MINIMUM_SPAN)
        & (span[:, base_j] >= MINIMUM_SPAN)
        & (np.abs(cosine) >= MINIMUM_COSINE)
        & np.where(polarity > 0, right, left)
    )
    loss = np.zeros_like(cosine)
    frames = np.arange(len(ca))[:, None]
    for step in (-1, 0, 1):
        gap = np.linalg.norm(ca[:, i + step] - ca[frames, j + polarity * step], axis=2)
        eligible &= gap <= MAXIMUM_GAP
        loss += (gap - ACROSS_SHEET_ANGSTROM) ** 2 / 3
    masked = np.where(eligible, loss, np.inf)
    if excluded is not None:
        for first, second, sign in excluded:
            columns = (i == first) & (j == second)
            masked[:, columns] = np.where(polarity[:, columns] == sign, np.inf, masked[:, columns])
    return i, j, polarity, masked


@dataclass(frozen=True, slots=True)
class StrandPrecursor:
    frame: int
    pair: StrandPair
    gap_loss: float
    ranking_loss: float


def phase_precursors(
    backbones: np.ndarray, sequence: str, *, excluded: set[tuple[int, int, int]] | None = None
) -> tuple[StrandPrecursor, ...]:
    """Rank the Cα-nearest representative of each pair and polarity by phase plus gap."""
    if len(backbones) == 0 or len(sequence) < MINIMUM_SEPARATION + 3:
        return ()
    i, j, polarity, masked = _precursor_grid(backbones, sequence, excluded)
    options = []
    columns = np.arange(len(i))
    for sign in (-1, 1):
        ranked = np.where(polarity == sign, masked, np.inf)
        first_frames = ranked.argmin(axis=0)
        finite = np.isfinite(ranked[first_frames, columns])
        for frame, pair in zip(first_frames[finite], columns[finite], strict=True):
            a, b = int(i[pair]), int(j[pair])
            phases = _legal_patterns(sequence, a, b, sign)
            phase_loss, bonds = min(
                (_phase_loss(backbones[frame], phase), phase) for phase in phases
            )
            gap_loss = float(masked[frame, pair])
            rank = gap_loss / ACROSS_SHEET_SD_ANGSTROM**2 + phase_loss
            options.append((rank, int(frame), a, b, sign, bonds, gap_loss))
    return tuple(
        StrandPrecursor(frame, StrandPair(a, b, sign, bonds), gap_loss, rank)
        for rank, frame, a, b, sign, bonds, gap_loss in sorted(options)
    )


def closest_precursor(
    backbones: np.ndarray,
    sequence: str,
    *,
    excluded: set[tuple[int, int, int]] | None = None,
    rank_by_phase: bool = False,
):
    """Select a frame and pair from its coordinates, with optional peptide-phase ranking."""
    if len(backbones) == 0 or len(sequence) < MINIMUM_SEPARATION + 3:
        return None
    if rank_by_phase:
        ranked = phase_precursors(backbones, sequence, excluded=excluded)
        if not ranked:
            return None
        return ranked[0].frame, ranked[0].pair, ranked[0].gap_loss
    i, j, polarity, masked = _precursor_grid(backbones, sequence, excluded)
    frame, pair = np.unravel_index(masked.argmin(), masked.shape)
    if not np.isfinite(masked[frame, pair]):
        return None
    a, b, sign = int(i[pair]), int(j[pair]), int(polarity[frame, pair])
    phases = _legal_patterns(sequence, a, b, sign)
    bonds = min(phases, key=lambda phase: _phase_loss(backbones[frame], phase))
    return int(frame), StrandPair(a, b, sign, bonds), float(masked[frame, pair])


def compatible_seed_index(
    backbones: np.ndarray, scores: np.ndarray, pair: StrandPair, seed_frame: int
) -> tuple[int, int]:
    """Choose the lowest stock-score frame with a similar same-phase register geometry."""
    ca = backbones[:, :, 1]
    a, b = np.asarray(pair.registers).T
    left_span = ca[:, a[-1]] - ca[:, a[0]]
    right_span = pair.polarity * (ca[:, b[-1]] - ca[:, b[0]])
    left_length = np.linalg.norm(left_span, axis=1)
    right_length = np.linalg.norm(right_span, axis=1)
    alignment = np.sum(left_span * right_span, axis=1) / np.maximum(
        left_length * right_length, 1e-12
    )
    gaps = np.linalg.norm(ca[:, a] - ca[:, b], axis=-1)
    rms = np.sqrt(np.mean((gaps - ACROSS_SHEET_ANGSTROM) ** 2, axis=1))
    compatible = (
        (left_length >= MINIMUM_SPAN)
        & (right_length >= MINIMUM_SPAN)
        & (pair.polarity * alignment >= MINIMUM_COSINE)
        & (gaps.max(axis=1) <= MAXIMUM_GAP)
        & (rms <= rms[seed_frame] + 0.75)
    )
    phase_limit = _phase_loss(backbones[seed_frame], pair.bonds) + 1.0
    admitted = [
        int(frame)
        for frame in np.flatnonzero(compatible)
        if _phase_loss(backbones[frame], pair.bonds) <= phase_limit
    ]
    if seed_frame not in admitted:
        admitted.append(seed_frame)
    return min(admitted, key=lambda frame: (scores[frame], frame)), len(admitted)


class LinkerObjective(ClashObjective):
    def __init__(
        self,
        start: BackboneModel,
        pair: StrandPair,
        *,
        directional: bool,
        release_arms: bool = False,
    ):
        super().__init__(start, include_cbeta=True)
        self.directional = directional
        sites = {
            (site.residue_index, site.name): index
            for index, site in enumerate(atomic_sites(start.sequence))
        }
        a, b = np.asarray(pair.registers).T
        self.across_left, self.across_right = self.ca_sites[a], self.ca_sites[b]
        self.oxygen = np.array([sites[a, "O"] for a, _ in pair.bonds])
        self.carbon = np.array([sites[a, "C"] for a, _ in pair.bonds])
        self.nitrogen = np.array([sites[d, "N"] for _, d in pair.bonds])
        self.previous_c = np.array([sites[d - 1, "C"] for _, d in pair.bonds])
        self.previous_o = np.array([sites[d - 1, "O"] for _, d in pair.bonds])
        coordinates = _template_coordinates(start)
        self.nh_scale = (
            1
            / np.linalg.norm(coordinates[self.previous_c] - coordinates[self.previous_o], axis=1)[
                :, None
            ]
        )
        lower, upper = (
            (pair.left - 1, pair.right + 2) if release_arms else (pair.left + 2, pair.right - 1)
        )
        self.active = np.array(
            [lower <= i < upper for i in (*self.phi, *range(len(start.sequence) - 1))]
        )

    def squared_motion(self, model: BackboneModel) -> tuple[float, np.ndarray]:
        """Return fixed-frame mean squared Cα motion and its torsion derivative."""
        ca = model.coordinates[:, 1]
        shift = ca - self.ca
        coordinates = np.zeros((len(self.residue), 3))
        gradient = np.zeros_like(coordinates)
        coordinates[self.ca_sites] = ca
        gradient[self.ca_sites] = (2 / len(self.sequence)) * shift
        return (
            float(np.sum(shift * shift) / len(self.sequence)),
            self._torsion_gradient(model, coordinates, gradient),
        )

    @staticmethod
    def _distance_loss(first, second, target, scale):
        vector = first - second
        distance = np.linalg.norm(vector, axis=1)
        delta = distance - target
        coefficient = 1 / (scale**2 * len(distance))
        gradient = (2 * coefficient * delta / np.maximum(distance, 1e-12))[:, None] * vector
        return float(coefficient * (delta @ delta)), gradient

    def evaluate(self, model: BackboneModel):
        coordinates = _template_coordinates(model)
        fixed, force, _ = self.fixed_penalty(coordinates)
        force *= 4.0
        shift = model.coordinates[:, 1] - self.ca
        drift_squared = float(np.sum(shift * shift))
        np.add.at(force, self.ca_sites, 0.05 * shift)
        across, gradient = self._distance_loss(
            coordinates[self.across_left],
            coordinates[self.across_right],
            ACROSS_SHEET_ANGSTROM,
            ACROSS_SHEET_SD_ANGSTROM,
        )
        np.add.at(force, self.across_left, gradient)
        np.add.at(force, self.across_right, -gradient)
        value = across + 4 * fixed + 0.025 * drift_squared
        if self.directional:
            n, c, o = coordinates[self.nitrogen], coordinates[self.carbon], coordinates[self.oxygen]
            h = n + (coordinates[self.previous_c] - coordinates[self.previous_o]) * self.nh_scale
            oh, force_oh = self._distance_loss(o, h, 1.9, 0.4)
            ch, force_ch = self._distance_loss(c, h, 2.7, 0.5)
            on, force_on = self._distance_loss(o, n, 2.9, 0.5)
            h_force = -(force_oh + force_ch) / 3
            np.add.at(force, self.oxygen, (force_oh + force_on) / 3)
            np.add.at(force, self.carbon, force_ch / 3)
            np.add.at(force, self.nitrogen, h_force - force_on / 3)
            np.add.at(force, self.previous_c, h_force * self.nh_scale)
            np.add.at(force, self.previous_o, -h_force * self.nh_scale)
            value += (oh + ch + on) / 3
        gradient = self._torsion_gradient(model, coordinates, force)
        return value, gradient, float(np.sqrt(drift_squared / len(self.sequence)))


@dataclass(frozen=True, slots=True)
class DockingResult:
    model: BackboneModel
    initial_loss: float | None
    loss: float | None
    evaluations: int
    drift_angstrom: float
    termination: str
    active_offsets: tuple[float, ...] = ()
    drift_violations: int = 0
    max_trial_drift_angstrom: float = 0.0


class _StopDocking(Exception):
    pass


def dock_linker(
    start: BackboneModel,
    pair: StrandPair,
    *,
    directional: bool,
    budget: ExecutionBudget,
    context: ExecutionContext | None = None,
) -> DockingResult:
    if start.geometry_library is not None:
        raise ValueError("Strand-linker docking requires fixed covalent geometry")
    objective = LinkerObjective(start, pair, directional=directional)
    return optimize_linker(objective, budget=budget, context=context)


def optimize_linker(
    objective: LinkerObjective,
    *,
    budget: ExecutionBudget,
    context: ExecutionContext | None = None,
    previous: DockingResult | None = None,
    explicit_constraint: bool = False,
    max_drift: float = MAXIMUM_DRIFT,
) -> DockingResult:
    """Spend an additional budget on a fixed objective, starting at its measured incumbent."""
    from scipy.optimize import minimize

    if not isfinite(max_drift) or max_drift <= 0:
        raise ValueError("The Cα motion limit must be positive and finite")
    if previous is not None and previous.drift_angstrom > max_drift:
        raise ValueError("The starting incumbent must satisfy the Cα motion limit")
    context = context or ExecutionContext()
    deadline = monotonic() + budget.max_wall_ms / 1000
    evaluations = 0
    violations = 0
    max_trial_drift = 0.0
    best = previous or DockingResult(objective.start, None, None, 0, 0.0, "unscored")
    initial = best.initial_loss

    last_offsets, last_point = None, None

    def sample(active_delta):
        nonlocal evaluations, initial, best, last_offsets, last_point, violations, max_trial_drift
        context.checkpoint()
        if monotonic() >= deadline:
            raise _StopDocking
        if (
            explicit_constraint
            and last_offsets is not None
            and np.array_equal(last_offsets, active_delta)
        ):
            return last_point
        if evaluations >= budget.max_evaluations:
            raise _StopDocking
        evaluations += 1
        delta = np.zeros(objective.size)
        delta[objective.active] = active_delta
        model = objective.build(delta)
        value, gradient, drift = objective.evaluate(model)
        if initial is None:
            initial = value
        max_trial_drift = max(max_trial_drift, drift)
        if drift > max_drift:
            violations += 1
        elif best.loss is None or value < best.loss:
            best = DockingResult(
                model, initial, value, evaluations, drift, "evaluating", tuple(active_delta)
            )
        point = value, gradient[objective.active], None, None
        if explicit_constraint:
            squared, d_squared = objective.squared_motion(model)
            point = (
                value,
                gradient[objective.active],
                1 - squared / max_drift**2,
                -d_squared[objective.active] / max_drift**2,
            )
            last_offsets, last_point = active_delta.copy(), point
        return point

    def scored(active_delta):
        return sample(active_delta)[:2]

    reason = "optimizer_stopped"
    nz = int(np.count_nonzero(objective.active))
    constraints = ()
    method = "L-BFGS-B"
    options = {"maxfun": budget.max_evaluations, "gtol": 1e-6, "ftol": 1e-11}
    if explicit_constraint:
        method = "SLSQP"
        options = {"maxiter": budget.max_evaluations, "ftol": 1e-8}
        constraints = (
            {
                "type": "ineq",
                "fun": lambda offsets: sample(offsets)[2],
                "jac": lambda offsets: sample(offsets)[3],
            },
        )
    try:
        result = minimize(
            scored,
            np.asarray(best.active_offsets) if best.active_offsets else np.zeros(nz),
            jac=True,
            method=method,
            bounds=[(-MAXIMUM_TORSION_STEP, MAXIMUM_TORSION_STEP)] * nz,
            constraints=constraints,
            options=options,
        )
        if result.success:
            reason = "converged"
    except _StopDocking:
        reason = "evaluation_budget" if evaluations >= budget.max_evaluations else "wall_budget"
    return DockingResult(
        best.model,
        best.initial_loss,
        best.loss,
        evaluations,
        best.drift_angstrom,
        reason,
        best.active_offsets,
        violations,
        max_trial_drift,
    )
