"""Bounded fixed-valence pivots that bring a specified Cα pair together."""

from dataclasses import dataclass, replace
from math import isfinite, pi
from typing import Literal

import numpy as np

from proteinlab.engine.geometry import BackboneModel, Torsions, wrap_angle


@dataclass(frozen=True, slots=True)
class ContactPivot:
    kind: Literal["phi", "psi"]
    index: int
    radians: float
    expected_distance: float
    opposite_distance: float

    def apply(self, torsions: Torsions, *, opposite: bool = False) -> Torsions:
        values = getattr(torsions, self.kind)
        angle = values[self.index]
        if angle is None:
            raise ValueError("The contact pivot needs a defined torsion")
        delta = -self.radians if opposite else self.radians
        changed = wrap_angle(angle + delta)
        return replace(
            torsions, **{self.kind: (*values[: self.index], changed, *values[self.index + 1 :])}
        )


def ranked_contact_pivots(
    model: BackboneModel, first: int, second: int, distance: float, max_angle: float
) -> list[ContactPivot]:
    """Calculate one minimum-displacement move toward the prescribed distance per axis.

    For a given pivot, the squared distance is a sinusoid in the torsion
    increment. Choose the nearest root on the shortest arc toward the
    minimum; truncate that arc if the target is outside the angular bound.
    """
    if (
        not 0 <= first < second - 1 < len(model.sequence) - 1
        or not isfinite(distance)
        or distance <= 0
        or not isfinite(max_angle)
        or not 0 < max_angle <= pi
    ):
        raise ValueError("Expected ordered Cα sites, a positive distance and a bounded angle")
    if model.geometry_library is not None:
        raise ValueError("A rigid suffix requires fixed valence geometry")

    xyz = model.coordinates
    kinds = ("phi", "psi")
    axes = [
        (kind, i)
        for i in range(first, second)
        for kind in kinds
        if kind == "psi" or (i > first and model.sequence[i] != "P")
    ]
    indexes = np.array([i for _, i in axes])
    origins = xyz[indexes, 1]
    vectors = np.array(
        [xyz[i, 1] - xyz[i, 0] if kind == "phi" else xyz[i, 2] - xyz[i, 1] for kind, i in axes]
    )
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    anchor = xyz[first, 1] - origins
    moving = xyz[second, 1] - origins
    anchor_axial = np.sum(anchor * unit, axis=1)
    moving_axial = np.sum(moving * unit, axis=1)
    anchor = anchor - anchor_axial[:, None] * unit
    moving = moving - moving_axial[:, None] * unit
    base = (anchor_axial - moving_axial) ** 2 + np.sum(anchor * anchor + moving * moving, axis=1)
    cosine = np.sum(anchor * moving, axis=1)
    sine = np.sum(anchor * np.cross(unit, moving), axis=1)
    amplitude = np.hypot(cosine, sine)
    active = np.flatnonzero(amplitude > 1e-12)
    phase = np.arctan2(sine[active], cosine[active])
    from_minimum = np.arccos(np.clip((base[active] - distance**2) / (2 * amplitude[active]), -1, 1))
    rotation = np.sign(phase) * np.minimum(np.maximum(np.abs(phase) - from_minimum, 0), max_angle)

    def predicted(angle):
        squared = base[active] - 2 * amplitude[active] * np.cos(angle - phase)
        return np.sqrt(np.maximum(squared, 0))

    moves = [
        ContactPivot(*axes[i], float(delta), float(forward), float(opposite))
        for i, delta, forward, opposite in zip(
            active, rotation, predicted(rotation), predicted(-rotation), strict=True
        )
        if abs(delta) > 1e-8
    ]
    return sorted(
        moves,
        key=lambda p: (
            max(0.0, abs(p.expected_distance - distance) - 1e-8),
            abs(p.radians),
            p.index,
        ),
    )
