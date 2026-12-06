"""Rigid strand-pair geometry fit in the receiving peptide's intrinsic frame."""

from dataclasses import dataclass
from math import radians, sin, sqrt
from time import monotonic

import numpy as np

from proteinlab.engine.atomic import atomic_sites
from proteinlab.engine.contracts import ExecutionBudget, ExecutionContext
from proteinlab.engine.energy import dssp_backbone_geometry
from proteinlab.engine.energy_data import score_parameters
from proteinlab.engine.geometry import BackboneModel, _frame
from proteinlab.engine.sheet_geometry import ACROSS_SHEET_ANGSTROM, ACROSS_SHEET_SD_ANGSTROM
from proteinlab.research.backbone_clash_repair import MARGIN_ANGSTROM
from proteinlab.research.packable_selection import _fixed_pairs, _template_coordinates
from proteinlab.research.strand_linker import StrandPair
from proteinlab.research.strand_pose import StrandPose

TRANSLATION_ANGSTROM = 4.0
ROTATION_RADIANS = radians(25)
PARAMETER_SCALE = np.array([ROTATION_RADIANS] * 3 + [TRANSLATION_ANGSTROM] * 3) / sqrt(3)
TETHER_SCALE = 0.10


def _skew(vector):
    x, y, z = vector
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def _rotation_tangents(vector):
    """Map rotation-vector increments to small left rotation increments."""
    theta2 = float(vector @ vector)
    cross = _skew(vector)
    if theta2 < 1e-8:
        square_coefficient = 0.5 - theta2 / 24
        cube_coefficient = 1 / 6 - theta2 / 120
    else:
        theta = sqrt(theta2)
        square_coefficient = 2 * sin(theta / 2) ** 2 / theta2
        cube_coefficient = (theta - sin(theta)) / (theta2 * theta)
    return np.eye(3) + square_coefficient * cross + cube_coefficient * (cross @ cross)


def assigned_directional_bonds(
    coordinates: np.ndarray, pair: StrandPair, *, bonds: tuple[tuple[int, int], ...] | None = None
) -> tuple[tuple[int, int], ...]:
    """Return only assigned directed edges satisfying the stock H-bond geometry and cutoff."""
    acceptors, donors = np.asarray(pair.bonds if bonds is None else bonds).T
    geometry = dssp_backbone_geometry(coordinates, donors, acceptors, directional=True)
    cutoff = score_parameters()[0]["hbond_cutoff_kcal_per_mole"]
    return tuple(
        (int(a), int(d))
        for a, d, energy in zip(geometry.acceptors, geometry.donors, geometry.energies, strict=True)
        if energy < cutoff
    )


def _phase_sites(start: BackboneModel, bonds: tuple[tuple[int, int], ...], first: int, anchor: int):
    xyz = start.coordinates
    nh = score_parameters()[0]["hbond_virtual_nh_angstrom"]
    for acceptor, donor in bonds:
        donation_moves = donor >= anchor
        if not (
            0 < donor < len(start.sequence)
            and start.sequence[donor] != "P"
            and (
                donation_moves
                and donor - 1 >= anchor
                and 0 <= acceptor < first
                or not donation_moves
                and donor < first
                and anchor <= acceptor < len(start.sequence)
            )
        ):
            raise ValueError("A virtual hydrogen and its carbonyl must stay in one rigid block")
        n = xyz[donor, 0]
        prev_co = xyz[donor - 1, 2] - xyz[donor - 1, 3]
        h = n + nh * prev_co / np.linalg.norm(prev_co)
        c, o = xyz[acceptor, 2:4]
        yield (n, h, o, c), donation_moves


class RigidPoseObjective:
    """Cα register, held cross-block clashes and optional amide–carbonyl geometry."""

    def __init__(self, start: BackboneModel, pair: StrandPair, *, directional: bool):
        self.start = start
        self.pair = pair
        self.first = pair.left + 2
        self.anchor = pair.right - 1
        if not 1 <= pair.left <= pair.right - 6 or pair.right >= len(start.sequence) - 1:
            raise ValueError("Expected distinct internal strand windows")
        xyz = start.coordinates
        self.center = xyz[pair.right, 1]
        self.axes = _frame(*xyz[pair.right, :3])
        a, b = np.asarray(pair.registers).T
        fixed = [*xyz[a, 1]]
        moving = [*xyz[b, 1]]
        desired = [ACROSS_SHEET_ANGSTROM] * len(a)
        weight = [1 / (ACROSS_SHEET_SD_ANGSTROM * sqrt(len(a)))] * len(a)
        if directional:
            for (n, h, o, c), donation_moves in _phase_sites(
                start, pair.bonds, self.first, self.anchor
            ):
                for acceptor_point, donor_point, goal, scale in (
                    (o, h, 1.9, 0.4),
                    (c, h, 2.7, 0.5),
                    (o, n, 2.9, 0.5),
                ):
                    fixed.append(acceptor_point if donation_moves else donor_point)
                    moving.append(donor_point if donation_moves else acceptor_point)
                    desired.append(goal)
                    weight.append(1 / (scale * sqrt(3 * len(pair.bonds))))
        self.contact_rows = len(desired)

        first, second, limits = _fixed_pairs(start.sequence, include_terminal_oxygen=True)
        residues = np.array([site.residue_index for site in atomic_sites(start.sequence)])
        protected = (residues[first] < self.first) & (residues[second] >= self.anchor)
        self.full_overlap_pairs = int(protected.sum())
        held, suffix = first[protected], second[protected]
        surfaces = limits[protected] + MARGIN_ANGSTROM
        template = _template_coordinates(start)
        displacement = np.linalg.norm(template[suffix] - self.center, axis=1)
        spread = TRANSLATION_ANGSTROM + 2 * displacement * sin(ROTATION_RADIANS / 2)
        initial = np.linalg.norm(template[suffix] - template[held], axis=1)
        reachable = initial <= surfaces + spread + 1e-10
        self.retained_overlap_pairs = int(reachable.sum())
        fixed.extend(template[held[reachable]])
        moving.extend(template[suffix[reachable]])
        desired.extend(surfaces[reachable])
        weight.extend([-2.0] * self.retained_overlap_pairs)
        self.held = (np.array(fixed) - self.center) @ self.axes
        self.moving = (np.array(moving) - self.center) @ self.axes
        self.targets = np.array(desired)
        self.weight = np.array(weight)

    def residual(self, parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        from scipy.spatial.transform import Rotation

        rotation, offset = np.split(parameters * PARAMETER_SCALE, 2)
        rotated = Rotation.from_rotvec(rotation).apply(self.moving)
        difference = rotated + offset - self.held
        distance = np.linalg.norm(difference, axis=1)
        error = distance - self.targets
        # Use the same signed derivative as the one-sided penetration residual.
        active = error[self.contact_rows :] < 0
        error[self.contact_rows :] = np.minimum(error[self.contact_rows :], 0)
        weights = self.weight.copy()
        weights[self.contact_rows :] *= active
        unit = difference / np.maximum(distance, 1e-12)[:, None]
        angular = np.cross(_rotation_tangents(rotation).T[None], rotated[:, None])
        d_rotation = np.einsum("ni,nki->nk", unit, angular)
        geometric_gradient = np.concatenate((d_rotation, unit), axis=1)
        gradient = geometric_gradient * weights[:, None] * PARAMETER_SCALE
        return (
            np.r_[error * self.weight, TETHER_SCALE * parameters],
            np.vstack((gradient, TETHER_SCALE * np.eye(6))),
        )

    def pose(self, parameters: np.ndarray) -> StrandPose:
        from scipy.spatial.transform import Rotation

        rotation, offset = np.split(parameters * PARAMETER_SCALE, 2)
        xyz = self.start.coordinates[self.anchor :]
        mobile = ((xyz - self.center) @ self.axes).reshape(-1, 3)
        output = (Rotation.from_rotvec(rotation).apply(mobile) + offset) @ self.axes.T + self.center
        suffix = output.reshape(xyz.shape)
        suffix.setflags(write=False)
        return StrandPose(self.first, self.anchor, suffix)


class AngularRigidPoseObjective(RigidPoseObjective):
    """Fit H···O distance and cosines using the QUARK β-sheet geometry survey."""

    def __init__(
        self,
        start: BackboneModel,
        pair: StrandPair,
        *,
        bonds: tuple[tuple[int, int], ...] | None = None,
    ):
        bonds = pair.bonds if bonds is None else bonds
        if len(set(bonds)) != len(bonds) or not set(pair.bonds).issubset(bonds):
            raise ValueError("Expected unique directional edges including the primary bridge")
        super().__init__(start, pair, directional=False)
        sites = tuple(_phase_sites(start, bonds, self.first, self.anchor))
        xyz = np.array([points for points, _ in sites])
        self.phase_points = (xyz - self.center) @ self.axes
        self.mobile = np.array([[moves, moves, not moves, not moves] for _, moves in sites])
        # Table I, Xu and Zhang (2012), doi:10.1002/prot.24065.
        if pair.polarity > 0:
            self.distance_scale = 0.30
            mean, sd = (155.0, 164.0), (11.77, 11.29)
        else:
            self.distance_scale = 0.26
            mean, sd = (151.0, 163.0), (12.38, 11.02)
        self.cos_target = np.cos(np.radians(mean))
        self.cos_scale = np.sin(np.radians(mean)) * np.radians(sd)
        self.normalization = sqrt(3 * len(sites))

    def residual(self, parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        from scipy.spatial.transform import Rotation

        base, base_jacobian = super().residual(parameters)
        rotation, offset = np.split(parameters * PARAMETER_SCALE, 2)
        mobile = Rotation.from_rotvec(rotation).apply(self.phase_points[self.mobile])
        points = self.phase_points.copy()
        points[self.mobile] = mobile + offset
        derivatives = np.zeros((*points.shape, 6))
        angular = np.cross(_rotation_tangents(rotation).T[None], mobile[:, None]).transpose(0, 2, 1)
        derivatives[self.mobile] = np.concatenate(
            (angular, np.broadcast_to(np.eye(3), angular.shape)), axis=-1
        )
        derivatives *= PARAMETER_SCALE

        distance_vector = points[:, 2] - points[:, 1]
        length = np.linalg.norm(distance_vector, axis=1)
        direction = distance_vector / np.maximum(length, 1e-12)[:, None]
        distance_gradient = np.einsum(
            "ni,nik->nk", direction, derivatives[:, 2] - derivatives[:, 1]
        )
        terms = [(length - 2.0) / self.distance_scale]
        gradients = [distance_gradient / self.distance_scale]
        for i, (a, vertex, b) in enumerate(((3, 2, 1), (2, 1, 0))):
            u, v = points[:, a] - points[:, vertex], points[:, b] - points[:, vertex]
            a_length = np.maximum(np.linalg.norm(u, axis=1), 1e-12)[:, None]
            b_length = np.maximum(np.linalg.norm(v, axis=1), 1e-12)[:, None]
            u, v = u / a_length, v / b_length
            projection = np.sum(u * v, axis=1)
            scale = self.cos_scale[i]
            du = (v - projection[:, None] * u) / a_length
            dv = (u - projection[:, None] * v) / b_length
            slope = np.einsum("ni,nik->nk", du, derivatives[:, a] - derivatives[:, vertex])
            slope += np.einsum("ni,nik->nk", dv, derivatives[:, b] - derivatives[:, vertex])
            terms.append((projection - self.cos_target[i]) / scale)
            gradients.append(slope / scale)
        return (
            np.concatenate((base, np.concatenate(terms) / self.normalization)),
            np.vstack((base_jacobian, np.vstack(gradients) / self.normalization)),
        )


@dataclass(frozen=True, slots=True)
class RigidPoseFit:
    pose: StrandPose
    calls: int
    initial_loss: float | None
    loss: float | None
    termination: str
    translation_angstrom: float
    rotation_radians: float
    full_overlap_pairs: int
    retained_overlap_pairs: int


class _PoseBudgetReached(Exception):
    pass


def fit_rigid_pose(
    objective: RigidPoseObjective,
    *,
    budget: ExecutionBudget,
    context: ExecutionContext | None = None,
) -> RigidPoseFit:
    """Fit a bounded proper transform, counting residual-and-Jacobian evaluations once."""
    from scipy.optimize import least_squares

    context = context or ExecutionContext()
    deadline = monotonic() + budget.max_wall_ms / 1000
    calls = 0
    best = np.zeros(6)
    best_loss = initial = None
    last = last_result = None

    def evaluate(parameters):
        nonlocal calls, initial, best_loss, best, last, last_result
        context.checkpoint()
        if monotonic() >= deadline:
            raise _PoseBudgetReached("wall_limit")
        if last is not None and np.array_equal(parameters, last):
            return last_result
        if calls >= budget.max_evaluations:
            raise _PoseBudgetReached("evaluation_budget")
        calls += 1
        residual, derivative = objective.residual(parameters)
        loss = float(residual @ residual)
        if initial is None:
            initial = loss
        if best_loss is None or loss < best_loss:
            best_loss, best = loss, parameters.copy()
        last, last_result = parameters.copy(), (residual, derivative)
        return last_result

    termination = "optimizer_stopped"
    try:
        result = least_squares(
            lambda x: evaluate(x)[0],
            np.zeros(6),
            jac=lambda x: evaluate(x)[1],
            bounds=(-1.0, 1.0),
            max_nfev=budget.max_evaluations,
        )
        if result.success:
            termination = "converged"
        elif calls >= budget.max_evaluations:
            termination = "evaluation_budget"
    except _PoseBudgetReached as error:
        termination = str(error)
    rotation, translation = np.split(best * PARAMETER_SCALE, 2)
    return RigidPoseFit(
        objective.pose(best),
        calls,
        initial,
        best_loss,
        termination,
        float(np.linalg.norm(translation)),
        float(np.linalg.norm(rotation)),
        objective.full_overlap_pairs,
        objective.retained_overlap_pairs,
    )
