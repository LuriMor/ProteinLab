"""Symmetric torsion-space proposals for the independent backbone model."""

from dataclasses import dataclass, replace
from math import isfinite, radians

from numpy.random import Generator

from proteinlab.engine.contracts import normalize_sequence
from proteinlab.engine.geometry import Torsions, wrap_angle

# Unique maximum at the center of a trans-Pro Top8000 contour grid cell.
# This is a backbone starting policy, without an atomically closed proline ring.
TRANS_PROLINE_PHI = radians(-59)
TRANS_PROLINE_PSI = radians(143)


def seed_trans_proline(sequence: str, angles: Torsions) -> Torsions:
    """Use the sourced trans-Pro representative at defined proline coordinates."""
    phi = tuple(
        TRANS_PROLINE_PHI if index and code == "P" else value
        for index, (code, value) in enumerate(zip(sequence, angles.phi, strict=True))
    )
    psi = tuple(
        TRANS_PROLINE_PSI if index and code == "P" and value is not None else value
        for index, (code, value) in enumerate(zip(sequence, angles.psi, strict=True))
    )
    return replace(angles, phi=phi, psi=psi)


@dataclass(frozen=True, slots=True)
class TorsionMoves:
    """Choose an active axis uniformly, then add a wrapped zero-mean Gaussian."""

    size: int
    phi_sites: tuple[int, ...]
    step_radians: float

    @classmethod
    def for_sequence(cls, sequence: str, step_degrees: float) -> "TorsionMoves":
        sequence = normalize_sequence(sequence)
        if not isfinite(step_degrees) or not 0 < step_degrees <= 180:
            raise ValueError("Torsion step must be finite and between 0 and 180 degrees")
        phi = tuple(index for index, code in enumerate(sequence) if index and code != "P")
        return cls(len(sequence), phi, radians(step_degrees))

    @property
    def count(self) -> int:
        return len(self.phi_sites) + self.size - 1

    def propose(self, angles: Torsions, rng: Generator) -> Torsions | None:
        if any(len(values) != self.size for values in (angles.phi, angles.psi, angles.omega)):
            raise ValueError("Torsion count does not match the move set")
        if not self.count:
            return None
        axis = int(rng.integers(self.count))
        if axis < len(self.phi_sites):
            kind, index = "phi", self.phi_sites[axis]
        else:
            kind, index = "psi", axis - len(self.phi_sites)
        vector = getattr(angles, kind)
        angle = vector[index]
        if angle is None or not isfinite(angle):
            raise ValueError("The proposed axis must be a finite, defined torsion")
        changed = wrap_angle(angle + float(rng.normal(scale=self.step_radians)))
        return replace(angles, **{kind: (*vector[:index], changed, *vector[index + 1 :])})
