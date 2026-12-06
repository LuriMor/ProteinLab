"""Research-only numerical fragment closure, with explicitly billed rebuilds.

The target is the input candidate's attachment frame, never a reference structure.
This damped Jacobian method is neither analytic KIC nor a reversible proposal.
"""

from dataclasses import dataclass, replace
from math import cos, isfinite, radians
from time import monotonic

import numpy as np

from proteinlab.engine.contracts import ExecutionContext
from proteinlab.engine.fragment_library import TorsionFragment
from proteinlab.engine.geometry import BackboneModel, _frame, build_backbone, wrap_angle
from proteinlab.engine.structure import validate_geometry, validate_model_integrity


@dataclass(frozen=True, slots=True)
class FragmentSpliceResult:
    model: BackboneModel | None
    best_model: BackboneModel | None
    attempted_builds: int
    termination: str
    anchor_index: int
    initial_max_error_angstrom: float | None
    final_max_error_angstrom: float | None
    final_frame_rmsd_angstrom: float | None
    adjustable_torsions: int
    elapsed_seconds: float


def _attachment_jacobian(model, anchor, sites):
    """Cartesian endpoint derivative per radian, independently finite-difference tested."""
    points = model.coordinates[anchor, :3]
    columns = []
    for kind, index in sites:
        n, ca, c = model.coordinates[index, :3]
        origin, axis = (ca, ca - n) if kind == "phi" else (c, c - ca)
        axis = axis / np.linalg.norm(axis)
        derivative = np.cross(axis, points - origin)
        if index == anchor:
            derivative[:2] = 0  # only anchor phi is eligible; N and CA are upstream
        columns.append(derivative.ravel())
    return np.stack(columns, axis=1) if columns else np.empty((9, 0))


def splice_fragment(
    start_model: BackboneModel,
    fragment: TorsionFragment,
    start: int,
    *,
    flank_residues: int = 3,
    max_builds: int = 64,
    tolerance_angstrom: float = 0.01,
    max_wall_seconds: float = 1.0,
    max_adjustment_degrees: float = 90.0,
    context: ExecutionContext | None = None,
) -> FragmentSpliceResult:
    """Insert donor phi/psi then close a downstream N/CA/C frame in world coordinates.

    Acceptance requires EACH of the three atom errors <= tolerance_angstrom.
    Flanks alone move; target Pro phi, omega and terminal masks are immutable.
    A right attachment residue is required; unsupported terminal splices fail early.
    Every full construction, including unsuccessful line-search trials, is billed.
    Cancellation propagates; the local wall limit is cooperative between builds.
    Accepted covalent geometry is checked, but steric/energy scoring belongs to caller.
    """
    clock = monotonic()
    if (
        isinstance(max_builds, bool)
        or not isinstance(max_builds, int)
        or max_builds < 1
        or isinstance(flank_residues, bool)
        or not isinstance(flank_residues, int)
        or flank_residues < 1
        or not all(
            isfinite(v) and v > 0
            for v in (tolerance_angstrom, max_wall_seconds, max_adjustment_degrees)
        )
    ):
        raise ValueError("Expected positive finite closure limits and integer build/flank caps")
    validate_model_integrity(start_model)
    if not validate_geometry(start_model).valid:
        raise ValueError("Input backbone has invalid covalent geometry")
    if start_model.geometry_library is not None:
        raise ValueError("Numerical splice currently supports fixed backbone geometry only")
    if any(v is not None and cos(v) > -1 + 1e-10 for v in start_model.torsions.omega):
        raise ValueError("Numerical splice requires trans omega")
    n = len(start_model.sequence)
    length = len(fragment.sequence)
    stop = start + length
    if (
        isinstance(start, bool)
        or not isinstance(start, int)
        or length < 2
        or not 0 <= start < stop < n
        or any(
            len(v) != length or not all(isfinite(x) for x in v)
            for v in (fragment.phi_radians, fragment.psi_radians, fragment.omega_radians)
        )
        or any(cos(v) >= 0 for v in fragment.omega_radians)
    ):
        raise ValueError("Expected a finite trans fragment with a downstream attachment")
    anchor = min(stop + flank_residues, n - 1)
    first = max(0, start - flank_residues)
    phi, psi = list(start_model.torsions.phi), list(start_model.torsions.psi)
    for i in range(start, stop):
        if phi[i] is not None and start_model.sequence[i] != "P":
            phi[i] = wrap_angle(fragment.phi_radians[i - start])
        if psi[i] is not None:
            psi[i] = wrap_angle(fragment.psi_radians[i - start])
    inserted = replace(start_model.torsions, phi=tuple(phi), psi=tuple(psi))
    sites = tuple(
        (kind, i)
        for i in range(first, anchor + 1)
        if not start <= i < stop
        for kind in ("phi", "psi")
        if getattr(inserted, kind)[i] is not None
        and (kind != "phi" or start_model.sequence[i] != "P")
        and (kind != "psi" or i < anchor)
    )
    target = start_model.coordinates[anchor, :3]
    base = np.array([getattr(inserted, kind)[i] for kind, i in sites])
    delta = np.zeros(len(sites))
    bound = radians(max_adjustment_degrees)
    builds = 0
    best = None
    initial = None
    best_error = float("inf")
    damping = 0.01
    termination = "build_cap"
    trial = delta.copy()
    while builds < max_builds:
        if context is not None:
            context.checkpoint()
            remaining = context.remaining_seconds()
            if remaining is not None and remaining <= 0:
                termination = "deadline"
                break
        if monotonic() - clock >= max_wall_seconds:
            termination = "wall_limit"
            break
        p, q = list(inserted.phi), list(inserted.psi)
        for value, (kind, i) in zip(base + trial, sites, strict=True):
            (p if kind == "phi" else q)[i] = wrap_angle(float(value))
        builds += 1
        model = build_backbone(start_model.sequence, replace(inserted, phi=tuple(p), psi=tuple(q)))
        # The builder starts in a canonical frame; callers may supply a rigidly
        # transformed candidate. The first N/CA/C triad is torsion invariant.
        if not np.array_equal(model.coordinates[0, :3], start_model.coordinates[0, :3]):
            rotation = _frame(*start_model.coordinates[0, :3]) @ _frame(*model.coordinates[0, :3]).T
            translation = start_model.coordinates[0, 1] - rotation @ model.coordinates[0, 1]
            model = replace(
                model,
                coordinates=model.coordinates @ rotation.T + translation,
                sidechain_centers=tuple(
                    None if v is None else rotation @ v + translation
                    for v in model.sidechain_centers
                ),
                cb_references=tuple(
                    None if v is None else rotation @ v + translation for v in model.cb_references
                ),
            )
        residual = (model.coordinates[anchor, :3] - target).ravel()
        error = float(np.dot(residual, residual))
        if initial is None:
            initial = float(np.linalg.norm(residual.reshape(3, 3), axis=1).max())
        if error < best_error:
            best, best_error, delta = model, error, trial.copy()
            damping = max(damping / 2, 1e-8)
        else:
            damping = min(damping * 10, 1e8)
        residual = (best.coordinates[anchor, :3] - target).ravel()
        if float(np.linalg.norm(residual.reshape(3, 3), axis=1).max()) <= tolerance_angstrom:
            termination = "closed"
            break
        if not sites:
            termination = "no_adjustable_torsions"
            break
        jacobian = _attachment_jacobian(best, anchor, sites)
        step = -jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping * np.eye(9), residual)
        largest = float(np.abs(step).max())
        if largest > radians(15):
            step *= radians(15) / largest
        trial = np.clip(delta + step, -bound, bound)
    accepted = best if termination == "closed" else None
    if accepted is not None:
        validate_model_integrity(accepted)
        if not validate_geometry(accepted).valid:
            raise ValueError("Closed backbone has invalid covalent geometry")
    errors = None if best is None else np.linalg.norm(best.coordinates[anchor, :3] - target, axis=1)
    return FragmentSpliceResult(
        accepted,
        best,
        builds,
        termination,
        anchor,
        initial,
        None if errors is None else float(errors.max()),
        None if errors is None else float(np.sqrt(np.mean(errors**2))),
        len(sites),
        monotonic() - clock,
    )
