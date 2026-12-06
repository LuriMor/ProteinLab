"""Constructive fixed-valence Cα-to-torsion initialization, without templates.

Each local inverse step solves a two-axis cone intersection analytically. A
small deterministic beam preserves alternative peptide-plane branches/initial
rolls. Incompatible/noisy steps use an explicitly measured closest-cone fallback.
Only final candidates invoke the full builder; atom placements are billed apart.
"""

from dataclasses import dataclass
from math import acos, atan2, cos, pi, radians, sin
from time import monotonic

import numpy as np

from proteinlab.engine.contracts import ExecutionBudget, ExecutionContext
from proteinlab.engine.geometry import (
    BackboneModel,
    Torsions,
    backbone_parameters,
    build_backbone,
    place_atom,
    wrap_angle,
)
from proteinlab.engine.structure import validate_geometry, validate_model_integrity
from proteinlab.research.ca_target_fit import proper_ca_alignment


@dataclass(frozen=True, slots=True)
class CAInitializerConfig:
    beam_width: int = 8
    initial_rolls: int = 4
    max_local_constructions: int = 20000
    keep_candidates: int = 4

    def __post_init__(self):
        if any(
            isinstance(x, bool) or not isinstance(x, int) or x < 1
            for x in (
                self.beam_width,
                self.initial_rolls,
                self.max_local_constructions,
                self.keep_candidates,
            )
        ):
            raise ValueError("Initializer counts must be positive integers")


@dataclass(frozen=True, slots=True)
class CAInitializerTrace:
    residue: int
    local_trials: int
    partial_atom_placements: int
    retained_states: int
    best_prefix_rmsd_angstrom: float


@dataclass(frozen=True, slots=True)
class CAInitializerCandidate:
    model: BackboneModel
    ca_rmsd_angstrom: float
    fitted_residues: int
    initial_roll: int
    infeasible_local_steps: int
    max_partial_rebuild_error_angstrom: float


@dataclass(frozen=True, slots=True)
class CAInitializerResult:
    best_model: BackboneModel
    candidates: tuple[CAInitializerCandidate, ...]
    full_builds: int
    setup_full_builds: int
    partial_atom_placements: int
    local_trials: int
    fitted_residues: int
    termination: str
    trace: tuple[CAInitializerTrace, ...]


@dataclass(slots=True)
class _State:
    roll: int
    frame: np.ndarray
    ca: list[np.ndarray]
    phi: list[float | None]
    psi: list[float | None]
    cost: float
    incompatible: int


def _unit(x):
    norm = np.linalg.norm(x)
    if norm <= 1e-12:
        raise ValueError("Cα initializer requires noncoincident local axes")
    return x / norm


def _basis(points):
    first = _unit(points[1] - points[0])
    normal = np.cross(first, points[2] - points[1])
    if np.linalg.norm(normal) <= 1e-12:
        reference = np.eye(3)[np.argmin(np.abs(first))]
        normal = np.cross(first, reference)
    normal = _unit(normal)
    return np.column_stack((first, np.cross(normal, first), normal))


def _rotate(points, origin, axis, angle):
    relative = points - origin
    return (
        origin
        + relative * cos(angle)
        + np.cross(axis, relative) * sin(angle)
        + np.sum(relative * axis, axis=-1, keepdims=True) * axis * (1 - cos(angle))
    )


def _phi_roots(direction, first_axis, target, projection, fixed):
    """Solve dot(R(first_axis, delta_phi) direction, target)=projection."""
    axial = first_axis * np.dot(first_axis, direction)
    radial = direction - axial
    a = float(np.dot(target, radial))
    b = float(np.dot(target, np.cross(first_axis, radial)))
    c = float(np.dot(target, axial))
    amplitude = float(np.hypot(a, b))
    if fixed:
        return (0.0,), abs(a + c - projection) > 1e-8
    if amplitude <= 1e-12:
        return (0.0,), abs(c - projection) > 1e-8
    z = (projection - c) / amplitude
    phase = atan2(b, a)
    if abs(z) > 1 + 1e-10:
        return (wrap_angle(phase if z > 0 else phase + pi),), True
    offset = acos(float(np.clip(z, -1, 1)))
    roots = sorted({wrap_angle(phase - offset), wrap_angle(phase + offset)})
    return tuple(roots), False


class _Stop(Exception):
    pass


def initialize_ca_target(
    start: BackboneModel,
    target_ca,
    *,
    config: CAInitializerConfig = CAInitializerConfig(),
    budget: ExecutionBudget,
    context: ExecutionContext | None = None,
) -> CAInitializerResult:
    """Return constructive initializers for an arbitrary finite Cα target.

    `budget.max_evaluations` caps final full builds; local place_atom calls have
    a separate explicit `max_local_constructions` cap. No setup full build is
    performed: only the provided start's first two residue frames and torsions
    are reused. Pro phi and all omega remain exactly the start values. Psi0 is
    held as an initial frame gauge; all other free phi/psi are locally inverted.
    The last phi is Cα-unobservable and remains held. Return models have standard
    builder L-chirality and coordinates, not reflected target coordinates.
    """
    target = np.asarray(target_ca, dtype=float).copy()
    proper_ca_alignment(start.coordinates[:, 1], target)
    if start.geometry_library is not None or not validate_geometry(start).valid:
        raise ValueError("Constructive initialization requires stock fixed-valence geometry")
    validate_model_integrity(start)
    context = context or ExecutionContext()
    deadline = monotonic() + budget.max_wall_ms / 1000
    placements = trials = 0
    trace = []

    def check():
        context.checkpoint()
        remaining = context.remaining_seconds()
        if monotonic() >= deadline or (remaining is not None and remaining <= 0):
            raise _Stop("wall_budget")

    def place(*args):
        nonlocal placements
        check()
        if placements >= config.max_local_constructions:
            raise _Stop("local_construction_cap")
        placements += 1
        return place_atom(*args)

    count = min(config.initial_rolls, config.beam_width)
    transform = _basis(target[:3]) @ _basis(start.coordinates[:3, 1]).T
    target = (target - target[0]) @ transform + start.coordinates[0, 1]
    initial_axis = _unit(start.coordinates[1, 1] - start.coordinates[0, 1])
    targets = [
        _rotate(target, start.coordinates[0, 1], initial_axis, 2 * pi * i / count)
        for i in range(count)
    ]
    states = [
        _State(
            roll,
            start.coordinates[1, :3].copy(),
            [start.coordinates[0, 1].copy(), start.coordinates[1, 1].copy()],
            list(start.torsions.phi),
            list(start.torsions.psi),
            float(np.sum((start.coordinates[:2, 1] - aim[:2]) ** 2)),
            0,
        )
        for roll, aim in enumerate(targets)
    ]
    parameters = tuple(backbone_parameters(code) for code in start.sequence)
    reason = "completed"
    try:
        check()
        for i in range(1, len(start.sequence) - 1):
            expanded = []
            for state in states:
                check()
                n, ca, c = state.frame
                params = parameters[i + 1]
                base_n = place(
                    n, ca, c, params.peptide_c_n, radians(params.ca_c_n_deg), state.psi[i]
                )
                base_ca = place(
                    ca,
                    c,
                    base_n,
                    params.n_ca,
                    radians(params.c_n_ca_deg),
                    start.torsions.omega[i + 1],
                )
                step = base_ca - ca
                desired = targets[state.roll][i + 1] - ca
                desired_norm = float(np.linalg.norm(desired))
                desired = (
                    desired * np.linalg.norm(step) / desired_norm if desired_norm > 1e-12 else step
                )
                first_axis = _unit(ca - n)
                roots, incompatible = _phi_roots(
                    c - ca,
                    first_axis,
                    desired,
                    float(np.dot(c - ca, step)),
                    start.sequence[i] == "P",
                )
                for shift in roots:
                    trials += 1
                    moved_c, moved_n, moved_ca = _rotate(
                        np.array([c, base_n, base_ca]), ca, first_axis, shift
                    )
                    second_axis = _unit(moved_c - ca)
                    a = moved_ca - ca
                    a -= second_axis * np.dot(second_axis, a)
                    b = desired - second_axis * np.dot(second_axis, desired)
                    psi_shift = atan2(
                        float(np.dot(second_axis, np.cross(a, b))), float(np.dot(a, b))
                    )
                    next_n, next_ca = _rotate(
                        np.array([moved_n, moved_ca]), ca, second_axis, psi_shift
                    )
                    next_c = place(
                        moved_c,
                        next_n,
                        next_ca,
                        params.ca_c,
                        radians(params.n_ca_c_deg),
                        state.phi[i + 1],
                    )
                    phi, psi = state.phi.copy(), state.psi.copy()
                    if start.sequence[i] != "P":
                        phi[i] = wrap_angle(phi[i] + shift)
                    psi[i] = wrap_angle(psi[i] + psi_shift)
                    error = next_ca - targets[state.roll][i + 1]
                    expanded.append(
                        _State(
                            state.roll,
                            np.array([next_n, next_ca, next_c]),
                            [*state.ca, next_ca],
                            phi,
                            psi,
                            state.cost + float(error @ error),
                            state.incompatible + int(incompatible),
                        )
                    )
            # Keep roll hypotheses represented rather than pruning every initial
            # gauge to the one favored by floating-point exact-fit ties.
            per_roll = max(1, config.beam_width // count)
            states = []
            for roll in range(count):
                group = [s for s in expanded if s.roll == roll]
                group.sort(key=lambda s: (round(s.cost, 18), s.incompatible, tuple(s.phi[1:])))
                states.extend(group[:per_roll])
            trace.append(
                CAInitializerTrace(
                    i + 1,
                    trials,
                    placements,
                    len(states),
                    float(np.sqrt(min(s.cost for s in states) / (i + 2))),
                )
            )
    except _Stop as stop:
        reason = str(stop)
    candidates = []
    builds = 0
    states.sort(key=lambda s: (s.cost, s.incompatible, s.roll))
    for state in states[: min(config.keep_candidates, budget.max_evaluations)]:
        try:
            check()
        except _Stop as stop:
            reason = str(stop)
            break
        builds += 1
        model = build_backbone(
            start.sequence,
            Torsions(tuple(state.phi), tuple(state.psi), start.torsions.omega),
            trans_omega_limit_degrees=start.trans_omega_limit_degrees,
        )
        # Verify that the counted final builder exactly realizes the local IK
        # prefix, allowing only the proper initial frame gauge transformation.
        _, rotation, translation = proper_ca_alignment(
            model.coordinates[0, :3], start.coordinates[0, :3]
        )
        realized = model.coordinates[: len(state.ca), 1] @ rotation + translation
        partial_error = float(np.max(np.abs(realized - np.asarray(state.ca))))
        if partial_error > 1e-7:
            raise ValueError("Local initializer and final full build disagree")
        rmsd = proper_ca_alignment(model.coordinates[:, 1], target_ca)[0]
        candidates.append(
            CAInitializerCandidate(
                model, rmsd, len(state.ca), state.roll, state.incompatible, partial_error
            )
        )
    candidates.sort(key=lambda c: (c.ca_rmsd_angstrom, c.initial_roll))
    return CAInitializerResult(
        candidates[0].model if candidates else start,
        tuple(candidates),
        builds,
        0,
        placements,
        trials,
        len(states[0].ca),
        reason,
        tuple(trace),
    )
