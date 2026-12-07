"""Propose trans peptide-plane rolls jointly before fixed-valence torsion fitting."""

from dataclasses import dataclass
from math import isfinite, pi

import numpy as np
from numpy.typing import NDArray

from proteinlab.engine.backbone_cdl import CDL_SOURCE_SHA256, COLUMN, BackboneCDL, residue_group
from proteinlab.engine.casp.steric import StericTopology, _nearby_pairs
from proteinlab.engine.geometry import BackboneModel, backbone_parameters, wrap_angle
from proteinlab.engine.ramachandran import category_for, contour_outliers
from proteinlab.engine.structural_metrics import kabsch_ca

_PHASE_COUNT = 36
MAX_SPAN_BUILDS = 12
_SPAN_TOLERANCE = 1e-8


@dataclass(frozen=True, slots=True)
class PeptidePlaneProposal:
    """Temporary atoms for torsion extraction, with approximate intra-residue angles."""

    coordinates: NDArray[np.float64]
    span_errors_angstrom: tuple[float, ...]
    trace_displacement_angstrom: float
    pair_comparisons: int
    hard_overlaps: int
    rms_bend_degrees: float


class PeptidePlaneProjectionError(ValueError):
    def __init__(self, message: str, span_errors_angstrom: tuple[float, ...]) -> None:
        super().__init__(message)
        self.span_errors_angstrom = span_errors_angstrom


def _unit(values: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(values, axis=-1, keepdims=True)
    if np.any(lengths < 1e-12):
        raise ValueError("Cannot place peptide planes on a degenerate Cα trace")
    return values / lengths


def _project_spans(source: np.ndarray, spans: np.ndarray) -> tuple[np.ndarray, tuple[float, ...]]:
    """Apply minimum-motion Newton steps using the tridiagonal edge Gram matrix."""
    coordinates = source.copy()
    errors = []
    for _ in range(MAX_SPAN_BUILDS):
        difference = np.diff(coordinates, axis=0)
        observed = np.linalg.norm(difference, axis=-1)
        residual = observed - spans
        error = float(np.max(np.abs(residual)))
        errors.append(error)
        if error <= _SPAN_TOLERANCE:
            return coordinates, tuple(errors)
        if np.any(observed < 1e-12):
            raise PeptidePlaneProjectionError(
                "Cannot place peptide planes on a degenerate Cα trace", tuple(errors)
            )
        directions = _unit(difference)
        adjacent = -np.sum(directions[:-1] * directions[1:], axis=-1)
        diagonal = np.full(len(spans), 2.0)
        for i, entry in enumerate(adjacent, start=1):
            scale = entry / diagonal[i - 1]
            diagonal[i] -= scale * entry
            residual[i] -= scale * residual[i - 1]
        residual[-1] /= diagonal[-1]
        for i in range(len(spans) - 2, -1, -1):
            residual[i] = (residual[i] - adjacent[i] * residual[i + 1]) / diagonal[i]
        force = directions * residual[:, None]
        coordinates[:-1] += force
        coordinates[1:] -= force
    raise PeptidePlaneProjectionError("Cα adjacent-span projection did not converge", tuple(errors))


def _terminals(canonical: np.ndarray, ca: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    first = kabsch_ca(canonical[:3, 1], ca[:3])
    last = kabsch_ca(canonical[-3:, 1], ca[-3:])
    if first is None or last is None:
        raise ValueError("Terminal Cα sites must define nondegenerate frames")
    n0 = ca[0] + (canonical[0, 0] - canonical[0, 1]) @ first.rotation
    c_end, o_end = ca[-1] + (canonical[-1, 2:] - canonical[-1, 1]) @ last.rotation
    return n0, c_end, o_end


def _bridge_options(ca: np.ndarray, canonical: np.ndarray, phase_offset: float) -> np.ndarray:
    mid = (ca[:-1] + ca[1:]) / 2
    axis = _unit(np.diff(ca, axis=0))
    before = ca[np.maximum(0, np.arange(len(axis)) - 1)] - mid
    after = ca[np.minimum(len(ca) - 1, np.arange(len(axis)) + 2)] - mid
    before -= (before * axis).sum(axis=-1, keepdims=True) * axis
    after -= (after * axis).sum(axis=-1, keepdims=True) * axis
    use_before = np.linalg.norm(before, axis=1) >= np.linalg.norm(after, axis=1)
    radial = _unit(np.where(use_before[:, None], before, after))
    transverse = np.cross(axis, radial)

    canonical_mid = (canonical[:-1, 1] + canonical[1:, 1]) / 2
    canonical_axis = _unit(np.diff(canonical[:, 1], axis=0))
    c = canonical[:-1, 2] - canonical_mid
    canonical_radial = _unit(c - (c * canonical_axis).sum(axis=-1, keepdims=True) * canonical_axis)
    groups = np.stack(
        (c, canonical[:-1, 3] - canonical_mid, canonical[1:, 0] - canonical_mid), axis=1
    )
    axial = (groups * canonical_axis[:, None, :]).sum(axis=-1)
    radius = (groups * canonical_radial[:, None, :]).sum(axis=-1)
    phases = (np.arange(_PHASE_COUNT) + phase_offset) * (2 * np.pi / _PHASE_COUNT)
    direction = (
        radial[:, None, :] * np.cos(phases)[None, :, None]
        + transverse[:, None, :] * np.sin(phases)[None, :, None]
    )
    return (
        mid[:, None, None, :]
        + axial[:, None, :, None] * axis[:, None, None, :]
        + radius[:, None, :, None] * direction[:, :, None, :]
    )


def _bend(n: np.ndarray, c: np.ndarray, center: np.ndarray, mean: float) -> np.ndarray:
    dot = (_unit(n - center) * _unit(c - center)).sum(axis=-1)
    return (np.arccos(np.clip(dot, -1, 1)) - mean) ** 2


def _angle_limits(sequence: str, cdl: BackboneCDL) -> tuple[float, ...]:
    if not isinstance(cdl, BackboneCDL) or cdl.source_sha256 != CDL_SOURCE_SHA256:
        raise ValueError("Peptide-plane outlier priority requires the pinned author CDL")
    groups = [residue_group(sequence, i) for i in range(len(sequence))]
    thresholds = {}
    for group in set(groups):
        column = COLUMN["NAC"]
        deviations = [
            row.deviations[column]
            for row in cdl.rows.get(group, ())
            if row.method == "B" and row.count > 0 and row.deviations[column] > 0
        ]
        if not deviations:
            raise ValueError(f"Missing measured CDL angle deviations for {group}")
        thresholds[group] = float(np.deg2rad(2 * np.median(deviations)) ** 2)
    return tuple(thresholds[group] for group in groups)


def _dihedral(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    axis = _unit(c - b)
    left, right = a - b, d - c
    sine = (np.cross(axis, left) * right).sum(axis=-1)
    cosine = (left * right).sum(axis=-1) - (axis * left).sum(axis=-1) * (axis * right).sum(axis=-1)
    return np.arctan2(sine, cosine)


def _adjacent_outliers(
    sequence: str, index: int, previous: np.ndarray, following: np.ndarray, ca: np.ndarray
) -> np.ndarray:
    phi = _dihedral(previous[:, None, 0], previous[:, None, 2], ca, following[None, :, 0])
    psi = _dihedral(previous[:, None, 2], ca, following[None, :, 0], following[None, :, 2])
    return contour_outliers(category_for(sequence, index, pi), phi, psi)


def count_hard_overlaps(coordinates: np.ndarray, topology: StericTopology) -> int:
    flattened = coordinates.reshape(-1, 3)
    first, second = _nearby_pairs(flattened, topology)
    distance = np.linalg.norm(flattened[first] - flattened[second], axis=-1)
    return int(np.count_nonzero(distance < topology.hard[first] + topology.hard[second]))


def place_trans_peptide_planes(
    source: NDArray[np.float64],
    canonical: BackboneModel,
    topology: StericTopology,
    *,
    phase_offset: float = 0.0,
    outlier_cdl: BackboneCDL | None = None,
) -> PeptidePlaneProposal:
    """Rank adjacent moving planes by collision count, then intra-residue angle error.

    Use only the supplied Cα shape. Canonical peptide bridges retain every
    inter-residue length and angle, but their relative rolls leave the
    intra-residue N–Cα–C angles approximate. Count all hard overlaps after
    selecting the rolls. Rebuild and validate the extracted torsions before
    treating the proposal as a finished backbone. An optional CDL adds the
    angle-tolerance and Ramachandran outlier counts as intermediate priorities.
    """
    source = np.asarray(source, dtype=np.float64)
    size = len(canonical.sequence)
    if size < 4 or source.shape != (size, 3) or not np.isfinite(source).all():
        raise ValueError("Expected one finite Cα row per canonical residue and at least four sites")
    if len(topology.path) != 4 * size or not isfinite(phase_offset) or not 0 <= phase_offset < 1:
        raise ValueError("Expected matching backbone topology and a phase in [0, 1)")
    if any(
        angle is None or not isfinite(angle) or abs(wrap_angle(angle - pi)) > 1e-10
        for angle in canonical.torsions.omega[1:]
    ):
        raise ValueError("Peptide-plane proposals require a canonical planar trans backbone")
    limits = _angle_limits(canonical.sequence, outlier_cdl) if outlier_cdl is not None else None
    coordinates = canonical.coordinates
    spans = np.linalg.norm(np.diff(coordinates[:, 1], axis=0), axis=-1)
    ca, span_errors = _project_spans(source, spans)
    try:
        n0, c_end, o_end = _terminals(coordinates, ca)
        bridge = _bridge_options(ca, coordinates, phase_offset)
    except ValueError as exc:
        raise PeptidePlaneProjectionError(str(exc), span_errors) from exc
    theta = [np.radians(backbone_parameters(code).n_ca_c_deg) for code in canonical.sequence]
    compare = 0
    predecessors = []
    columns = np.arange(_PHASE_COUNT)
    conflicts = np.zeros(_PHASE_COUNT, dtype=int)
    excess = np.zeros(_PHASE_COUNT, dtype=int)
    rare = np.zeros(_PHASE_COUNT, dtype=int)
    bend = _bend(n0, bridge[0, :, 0], ca[0], theta[0])
    for i in range(1, size - 1):
        local = np.zeros((_PHASE_COUNT, _PHASE_COUNT), dtype=int)
        for a, first in enumerate((4 * i - 2, 4 * i - 1, 4 * i)):
            for b, second in enumerate((4 * i + 2, 4 * i + 3, 4 * i + 4)):
                if topology.eligible(first, second):
                    distance = np.linalg.norm(
                        bridge[i - 1, :, None, a] - bridge[i, None, :, b], axis=-1
                    )
                    local += distance < topology.hard[first] + topology.hard[second]
                    compare += _PHASE_COUNT**2
        angle_error = _bend(bridge[i - 1, :, None, 2], bridge[i, None, :, 0], ca[i], theta[i])
        total_conflicts = conflicts[:, None] + local
        conflicts = total_conflicts.min(axis=0)
        eligible = total_conflicts == conflicts
        if limits is not None:
            total_excess = excess[:, None] + (angle_error > limits[i])
            eligible &= total_excess == np.where(eligible, total_excess, np.inf).min(axis=0)
            local_rare = _adjacent_outliers(canonical.sequence, i, bridge[i - 1], bridge[i], ca[i])
            total_rare = rare[:, None] + local_rare
            eligible &= total_rare == np.where(eligible, total_rare, np.inf).min(axis=0)
        accumulated = bend[:, None] + angle_error
        parent = np.argmin(np.where(eligible, accumulated, np.inf), axis=0)
        if limits is not None:
            excess = total_excess[parent, columns]
            rare = total_rare[parent, columns]
        predecessors.append(parent)
        bend = accumulated[parent, columns]
    bend += _bend(bridge[-1, :, 2], c_end, ca[-1], theta[-1])
    last = int(np.lexsort((bend, rare, excess, conflicts))[0])
    path = [last]
    for parent in reversed(predecessors):
        path.append(int(parent[path[-1]]))
    placed = bridge[np.arange(size - 1), path[::-1]]

    result = np.empty_like(coordinates)
    result[:, 1] = ca
    result[0, 0] = n0
    result[-1, 2:] = c_end, o_end
    result[:-1, 2] = placed[:, 0]
    result[:-1, 3] = placed[:, 1]
    result[1:, 0] = placed[:, 2]
    result.setflags(write=False)
    return PeptidePlaneProposal(
        result,
        span_errors,
        float(np.sqrt(np.mean(np.sum((source - ca) ** 2, axis=-1)))),
        compare,
        count_hard_overlaps(result, topology),
        float(np.degrees(np.sqrt(bend[last] / size))),
    )
