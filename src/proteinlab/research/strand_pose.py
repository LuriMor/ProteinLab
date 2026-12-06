"""Transfer a candidate-derived relative strand pose and close its connected linker."""

from dataclasses import dataclass, replace
from math import cos, radians
from time import monotonic

import numpy as np

from proteinlab.engine.atomic import atomic_sites
from proteinlab.engine.contracts import ExecutionBudget, ExecutionContext
from proteinlab.engine.fragment_splice import _attachment_jacobian
from proteinlab.engine.geometry import BackboneModel, Torsions, _frame, build_backbone, wrap_angle
from proteinlab.engine.structure import validate_geometry, validate_model_integrity
from proteinlab.research.packable_selection import _fixed_pairs, _template_coordinates
from proteinlab.research.strand_linker import MINIMUM_SPAN, StrandPair

ATTACHMENT_TOLERANCE = 0.05
MINIMUM_GAP_REDUCTION = 2.0
MAXIMUM_ADJUSTMENT = radians(90)
MAXIMUM_RIGID_TRANSLATION = 4.0
MAXIMUM_RIGID_ROTATION = radians(25)


@dataclass(frozen=True, slots=True)
class StrandPose:
    first_connector: int
    attachment: int
    suffix_target: np.ndarray


@dataclass(frozen=True, slots=True)
class StrandPoseResult:
    model: BackboneModel | None
    attempted_builds: int
    full_builds: int
    termination: str
    initial_max_error: float | None
    final_max_error: float | None
    suffix_rmsd: float | None
    contour_length: float
    target_distance: float


def receiving_frame(backbones, scores, proposed_backbone, pair: StrandPair):
    """Choose the lowest-score receiving frame with a genuinely separated strand pair."""
    left, right = pair.left, pair.right
    ca = backbones[:, :, 1]
    proposed_ca = proposed_backbone[:, 1]
    eligible = (
        (np.linalg.norm(ca[:, left + 1] - ca[:, left - 1], axis=1) >= MINIMUM_SPAN)
        & (np.linalg.norm(ca[:, right + 1] - ca[:, right - 1], axis=1) >= MINIMUM_SPAN)
        & (
            np.linalg.norm(ca[:, left] - ca[:, right], axis=1)
            >= np.linalg.norm(proposed_ca[left] - proposed_ca[right]) + MINIMUM_GAP_REDUCTION
        )
    )
    admitted = np.flatnonzero(eligible)
    if not len(admitted):
        return None
    return int(admitted[np.argmin(scores[admitted])])


def transfer_strand_pose(
    receiver: BackboneModel, donor: BackboneModel, pair: StrandPair
) -> StrandPose:
    """Preserve receiver suffix internals and move its right frame into the donor's local pose."""
    if receiver.sequence != donor.sequence:
        raise ValueError("Cross-trajectory strand poses require identical sequences")
    left, right = pair.left, pair.right
    if not 1 <= left <= right - 6 or right >= len(receiver.sequence) - 1:
        raise ValueError("Expected two distinct internal strand windows and a connector")
    recipient = receiver.coordinates
    source = donor.coordinates
    align_left = _frame(*recipient[left, :3]) @ _frame(*source[left, :3]).T
    right_target_ca = recipient[left, 1] + align_left @ (source[right, 1] - source[left, 1])
    right_target_frame = align_left @ _frame(*source[right, :3])
    transport = right_target_frame @ _frame(*recipient[right, :3]).T
    target = (recipient[right - 1 :] - recipient[right, 1]) @ transport.T + right_target_ca
    target.setflags(write=False)
    return StrandPose(left + 2, right - 1, target)


def bounded_strand_pose(
    receiver: BackboneModel, desired: StrandPose, *, rotate: bool
) -> StrandPose:
    """Move the right center toward the desired pose with explicit rigid motion caps."""
    right = desired.attachment + 1
    center = receiver.coordinates[right, 1]
    shift = desired.suffix_target[1, 1] - center
    translation_scale = MAXIMUM_RIGID_TRANSLATION / max(
        np.linalg.norm(shift), MAXIMUM_RIGID_TRANSLATION
    )
    suffix = receiver.coordinates[desired.attachment :]
    if rotate:
        from scipy.spatial.transform import Rotation

        transform = (
            _frame(*desired.suffix_target[1, :3]) @ _frame(*receiver.coordinates[right, :3]).T
        )
        vector = Rotation.from_matrix(transform).as_rotvec()
        rotation_scale = MAXIMUM_RIGID_ROTATION / max(
            np.linalg.norm(vector), MAXIMUM_RIGID_ROTATION
        )
        suffix = (suffix - center) @ Rotation.from_rotvec(
            rotation_scale * vector
        ).as_matrix().T + center
    target = suffix + translation_scale * shift
    target.setflags(write=False)
    return replace(desired, suffix_target=target)


def certified_immutable_clashes(receiver: BackboneModel, pose: StrandPose) -> int:
    """Count protected prefix/suffix overlaps that survive the anchor tolerance."""
    if receiver.geometry_library is not None:
        raise ValueError("A fixed-valence suffix is required for an invariant clash certificate")
    anchor = receiver.coordinates[pose.attachment, :3]
    desired = pose.suffix_target[0, :3]
    rotation = _frame(*desired) @ _frame(*anchor).T
    if not np.allclose((anchor - anchor[1]) @ rotation.T + desired[1], desired, rtol=0, atol=1e-9):
        raise ValueError("A rigid N/CA/C target is required for an invariant clash certificate")

    left, right, limits = _fixed_pairs(receiver.sequence, include_terminal_oxygen=True)
    residues = np.array([site.residue_index for site in atomic_sites(receiver.sequence)])
    protected = (residues[left] < pose.first_connector) & (residues[right] >= pose.attachment)
    prefix, suffix, limits = left[protected], right[protected], limits[protected]
    if not len(prefix):
        return 0

    template = _template_coordinates(receiver)
    local = template[suffix] - anchor[1]
    moved = local @ rotation.T + desired[1]
    separation = np.linalg.norm(template[prefix] - moved, axis=1)
    # For proper rotations, the difference has two identical nonzero singular values.
    # The N/CA/C frame limits that rotation error even for atoms far down the suffix.
    singular_value = np.linalg.svd((anchor[[0, 2]] - anchor[1]).T, compute_uv=False)[-1]
    epsilon = ATTACHMENT_TOLERANCE + 1e-9
    maximum_motion = epsilon * (1 + 2 * np.sqrt(2) * np.linalg.norm(local, axis=1) / singular_value)
    return int(np.count_nonzero(separation + maximum_motion < limits))


class _StopClosure(Exception):
    pass


def fit_connector(
    receiver: BackboneModel,
    donor: BackboneModel,
    pose: StrandPose,
    *,
    start_from_donor: bool,
    budget: ExecutionBudget,
    context: ExecutionContext | None = None,
) -> StrandPoseResult:
    """Fit the pose's first suffix triad while reconstructing only the needed prefix at each trial."""
    from scipy.optimize import least_squares

    if receiver.sequence != donor.sequence or receiver.geometry_library is not None:
        raise ValueError(
            "Connector closure requires identical sequences and fixed covalent geometry"
        )
    if any(angle is not None and cos(angle) > -1 + 1e-10 for angle in receiver.torsions.omega):
        raise ValueError("Connector closure currently requires planar trans omega")
    validate_model_integrity(receiver)
    if not validate_geometry(receiver).valid:
        raise ValueError("Receiver has invalid covalent geometry")
    context = context or ExecutionContext()
    context.checkpoint()
    deadline = monotonic() + budget.max_wall_ms / 1000
    first, anchor = pose.first_connector, pose.attachment
    target = pose.suffix_target[0, :3]
    # The first active phi/psi leaves its N and CA fixed, allowing a tighter contour bound.
    chain = receiver.coordinates[:, :3].reshape(-1, 3)[3 * first + 1 : 3 * anchor + 1]
    contour = float(np.linalg.norm(np.diff(chain, axis=0), axis=1).sum())
    distance = float(np.linalg.norm(target[0] - chain[0]))
    if distance > contour + ATTACHMENT_TOLERANCE:
        return StrandPoseResult(
            None, 0, 0, "contour_unreachable", None, None, None, contour, distance
        )
    sites = tuple(
        (angle, i)
        for i in range(first, anchor)
        for angle in ("phi", "psi")
        if angle != "phi" or receiver.sequence[i] != "P"
    )
    basis = donor.torsions if start_from_donor else receiver.torsions
    base = np.array([getattr(basis, kind)[i] for kind, i in sites])

    def with_angles(offsets):
        phi, psi = list(receiver.torsions.phi), list(receiver.torsions.psi)
        for value, (kind, i) in zip(base + offsets, sites, strict=True):
            (phi if kind == "phi" else psi)[i] = wrap_angle(float(value))
        return replace(receiver.torsions, phi=tuple(phi), psi=tuple(psi))

    builds = 0
    best_error = initial = None
    exact = None
    last_offsets = last_value = None

    def evaluate(offsets):
        nonlocal builds, best_error, initial, exact, last_offsets, last_value
        context.checkpoint()
        if monotonic() >= deadline:
            raise _StopClosure("wall_limit")
        if last_offsets is not None and np.array_equal(offsets, last_offsets):
            return last_value
        if builds >= budget.max_evaluations:
            raise _StopClosure("build_cap")
        angles = with_angles(offsets)
        prefix = Torsions(
            angles.phi[: anchor + 1], (*angles.psi[:anchor], None), angles.omega[: anchor + 1]
        )
        partial = build_backbone(receiver.sequence[: anchor + 1], prefix)
        builds += 1
        residual = partial.coordinates[anchor, :3] - target
        error = float(np.linalg.norm(residual, axis=1).max())
        if initial is None:
            initial = error
        if best_error is None or error < best_error:
            best_error = error
        if error <= ATTACHMENT_TOLERANCE:
            exact = angles
            raise _StopClosure("closed")
        last_offsets = offsets.copy()
        last_value = residual.ravel(), _attachment_jacobian(partial, anchor, sites)
        return last_value

    termination = "optimizer_stopped"
    try:
        least_squares(
            lambda offsets: evaluate(offsets)[0],
            np.zeros(len(sites)),
            jac=lambda offsets: evaluate(offsets)[1],
            bounds=(-MAXIMUM_ADJUSTMENT, MAXIMUM_ADJUSTMENT),
            max_nfev=budget.max_evaluations,
        )
        if builds == budget.max_evaluations:
            termination = "build_cap"
    except _StopClosure as error:
        termination = str(error)

    if exact is None:
        return StrandPoseResult(
            None, builds, 0, termination, initial, best_error, None, contour, distance
        )
    model = build_backbone(receiver.sequence, exact)
    validate_model_integrity(model)
    error = float(np.linalg.norm(model.coordinates[anchor, :3] - target, axis=1).max())
    if error > ATTACHMENT_TOLERANCE or not validate_geometry(model).valid:
        raise ValueError("The full receiver failed the independently checked attachment")
    shift = model.coordinates[anchor : anchor + len(pose.suffix_target)] - pose.suffix_target
    suffix_rmsd = float(np.sqrt(np.mean(np.sum(shift**2, axis=-1))))
    return StrandPoseResult(
        model, builds, 1, termination, initial, error, suffix_rmsd, contour, distance
    )


@dataclass(frozen=True, slots=True)
class BlockGraftResult:
    model: BackboneModel | None
    termination: str
    setup_builds: int
    upstream: StrandPoseResult | None
    downstream: StrandPoseResult | None
    block_rmsd: float | None

    @property
    def attempted_builds(self) -> int:
        return sum(item.attempted_builds for item in (self.upstream, self.downstream) if item)

    @property
    def full_builds(self) -> int:
        return self.setup_builds + sum(
            item.full_builds for item in (self.upstream, self.downstream) if item
        )


def placed_strand_block(receiver: BackboneModel, donor: BackboneModel, pair: StrandPair):
    """Return the contiguous donor block in the receiving left-center frame."""
    host, source = receiver.coordinates, donor.coordinates
    left = pair.left
    align_left = _frame(*host[left, :3]) @ _frame(*source[left, :3]).T
    return (source[left - 1 : pair.right + 2] - source[left, 1]) @ align_left.T + host[left, 1]


def graft_intact_block(
    receiver: BackboneModel,
    donor: BackboneModel,
    pair: StrandPair,
    *,
    start_from_donor: bool,
    budget: ExecutionBudget,
    context: ExecutionContext | None = None,
) -> BlockGraftResult:
    """Place the complete donor strand block and close each connector around it."""
    if receiver.sequence != donor.sequence or receiver.geometry_library is not None:
        raise ValueError("Block grafting requires identical sequences and fixed valence")
    if budget.max_wall_ms < 2 or budget.max_evaluations < 2:
        raise ValueError("Set a positive budget for each of the two connectors")
    if not 1 <= pair.left <= pair.right - 6 or pair.right >= len(receiver.sequence) - 1:
        raise ValueError("Expected two distinct internal strand windows")
    context = context or ExecutionContext()
    context.checkpoint()
    first, stop = pair.left - 1, pair.right + 2
    upstream = max(1, first - 4)
    downstream = min(len(receiver.sequence) - 1, stop + 6)

    def active_count(begin, end):
        return sum(1 if receiver.sequence[i] == "P" else 2 for i in range(begin, end))

    if active_count(upstream, first) < 6 or active_count(stop, downstream) < 6:
        return BlockGraftResult(None, "insufficient_flank_torsions", 0, None, None, None)

    phi, psi = list(receiver.torsions.phi), list(receiver.torsions.psi)
    for i in range(first, stop):
        if receiver.sequence[i] == "P":
            if abs(wrap_angle(phi[i] - donor.torsions.phi[i])) > 1e-8:
                return BlockGraftResult(None, "held_pro_mismatch", 0, None, None, None)
        else:
            phi[i] = donor.torsions.phi[i]
        psi[i] = donor.torsions.psi[i]
    angles = replace(receiver.torsions, phi=tuple(phi), psi=tuple(psi))
    hybrid = build_backbone(receiver.sequence, angles)
    host = receiver.coordinates
    target = placed_strand_block(receiver, donor, pair)
    flank = ExecutionBudget(
        max_evaluations=budget.max_evaluations // 2, max_wall_ms=budget.max_wall_ms // 2
    )
    upstream_fit = fit_connector(
        hybrid,
        donor,
        StrandPose(upstream, first, target),
        start_from_donor=start_from_donor,
        budget=flank,
        context=context,
    )
    if upstream_fit.model is None:
        return BlockGraftResult(None, "upstream_failed", 1, upstream_fit, None, None)
    downstream_fit = fit_connector(
        upstream_fit.model,
        receiver,
        StrandPose(stop, downstream, host[downstream:]),
        start_from_donor=False,
        budget=flank,
        context=context,
    )
    if downstream_fit.model is None:
        return BlockGraftResult(None, "downstream_failed", 1, upstream_fit, downstream_fit, None)
    shift = downstream_fit.model.coordinates[first:stop] - target
    rms = float(np.sqrt(np.mean(np.sum(shift**2, axis=-1))))
    return BlockGraftResult(downstream_fit.model, "closed", 1, upstream_fit, downstream_fit, rms)
