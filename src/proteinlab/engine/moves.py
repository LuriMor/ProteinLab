"""Symmetric torsion-space proposals for the independent backbone model."""

from dataclasses import dataclass, replace
from math import isfinite, pi, radians

from numpy.random import Generator

from proteinlab.engine.contracts import normalize_sequence
from proteinlab.engine.fragment_library import (
    FragmentLibrary,
    FragmentPlacement,
    fragment_placements,
)
from proteinlab.engine.geometry import Torsions, wrap_angle

# Unique maximum at the center of a trans-Pro Top8000 contour grid cell.
# This is a backbone starting policy, without an atomically closed proline ring.
TRANS_PROLINE_PHI = radians(-59)
TRANS_PROLINE_PSI = radians(143)

# Reflection about the midpoint exchanges the extended starting basin (-120°, 140°)
# and the alpha peak (-65°, -45°) of the bundled Top2018 general count grid.
SEGMENT_PHI_SUM = radians(-120 - 65)
SEGMENT_PSI_SUM = radians(140 - 45)
SEGMENT_LENGTHS = (3, 9)
TURN_ANGLES = (
    ((-60, -30), (-90, 0)),  # Type I
    ((-60, 120), (80, 0)),  # Type II
    ((60, 30), (90, 0)),  # Type I′
    ((60, -120), (-80, 0)),  # Type II′
)
TURN_REFLECTIONS = tuple(
    tuple((radians(-120 + phi), radians(140 + psi)) for phi, psi in turn) for turn in TURN_ANGLES
)
# Sourced strand anchor and observed mean II-prime turn; see beta-motifs.md.
# The reflection sums exchange the standard extended start with this whole motif.
HAIRPIN_ARM_LENGTHS = (2, 3, 4)
HAIRPIN_STRAND = (radians(-120 - 139), radians(140 + 135))
HAIRPIN_TURN = (
    (radians(-120 + 60), radians(140 - 126)),
    (radians(-120 - 91), radians(140 + 1)),
)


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
    """Mix wrapped Gaussian axis moves with optional reversible segment moves."""

    size: int
    phi_sites: tuple[int, ...]
    step_radians: float
    segment_probability: float = 0.0
    turn_windows: tuple[tuple[int, int], ...] = ()
    hairpin_windows: tuple[tuple[int, int], ...] = ()
    fragment_probability: float = 0.0
    fragment_windows: tuple[FragmentPlacement, ...] = ()
    broad_pivot_probability: float = 0.0

    @classmethod
    def for_sequence(
        cls,
        sequence: str,
        step_degrees: float,
        *,
        segment_probability: float = 0.0,
        include_turns: bool = False,
        include_hairpins: bool = False,
        fragment_library: FragmentLibrary | None = None,
        fragment_probability: float = 0.0,
        broad_pivot_probability: float = 0.0,
    ) -> "TorsionMoves":
        sequence = normalize_sequence(sequence)
        if not isfinite(step_degrees) or not 0 < step_degrees <= 180:
            raise ValueError("Torsion step must be finite and between 0 and 180 degrees")
        if not 0 <= segment_probability <= 1:
            raise ValueError("Segment proposal probability must be between 0 and 1")
        if not 0 <= fragment_probability <= 1:
            raise ValueError("Fragment proposal probability must be between 0 and 1")
        if fragment_probability and fragment_library is None:
            raise ValueError("Fragment proposals require an explicit empirical library")
        if not 0 <= broad_pivot_probability <= 1:
            raise ValueError("Broad pivot probability must be between 0 and 1")
        phi = tuple(index for index, code in enumerate(sequence) if index and code != "P")
        turns = ()
        if include_turns:
            # Keep both flanking residues. Favor Gly at positive φ sites and avoid
            # moves requiring a Pro φ adjustment in the second position.
            turns = tuple(
                (start, kind)
                for start in range(1, len(sequence) - 2)
                for kind, ((first_phi, _), (second_phi, _)) in enumerate(TURN_ANGLES)
                if sequence[start + 1] != "P"
                and (first_phi < 0 or sequence[start] == "G")
                and (second_phi < 0 or sequence[start + 1] == "G")
            )
        hairpins = (
            tuple(
                (start, arm)
                for arm in HAIRPIN_ARM_LENGTHS
                for start in range(len(sequence) - (2 * arm + 2) + 1)
                if "P" not in sequence[start + arm : start + arm + 2]
            )
            if include_hairpins
            else ()
        )
        fragments = (
            fragment_placements(sequence, fragment_library)
            if fragment_probability and fragment_library is not None
            else ()
        )
        return cls(
            len(sequence),
            phi,
            radians(step_degrees),
            segment_probability,
            turns,
            hairpins,
            fragment_probability,
            fragments,
            broad_pivot_probability,
        )

    @property
    def count(self) -> int:
        return len(self.phi_sites) + self.size - 1

    def propose(self, angles: Torsions, rng: Generator) -> Torsions | None:
        if any(len(values) != self.size for values in (angles.phi, angles.psi, angles.omega)):
            raise ValueError("Torsion count does not match the move set")
        if not self.count:
            return None
        if self.fragment_windows and rng.random() < self.fragment_probability:
            placement = self.fragment_windows[int(rng.integers(len(self.fragment_windows)))]
            return self._reflect(angles, placement.start, placement.reflection_sums)
        if (
            self.segment_probability
            and self.size >= SEGMENT_LENGTHS[0]
            and rng.random() < self.segment_probability
        ):
            if self.hairpin_windows and rng.random() < 0.5:
                start, arm = self.hairpin_windows[int(rng.integers(len(self.hairpin_windows)))]
                return self.reflect_hairpin(angles, start, arm)
            if self.turn_windows and rng.random() < 0.5:
                start, kind = self.turn_windows[int(rng.integers(len(self.turn_windows)))]
                return self._reflect(angles, start, TURN_REFLECTIONS[kind])
            lengths = tuple(length for length in SEGMENT_LENGTHS if length <= self.size)
            length = lengths[int(rng.integers(len(lengths)))]
            start = int(rng.integers(self.size - length + 1))
            return self.reflect_segment(angles, start, start + length)
        axis = int(rng.integers(self.count))
        if axis < len(self.phi_sites):
            kind, index = "phi", self.phi_sites[axis]
        else:
            kind, index = "psi", axis - len(self.phi_sites)
        vector = getattr(angles, kind)
        angle = vector[index]
        if angle is None or not isfinite(angle):
            raise ValueError("The proposed axis must be a finite, defined torsion")
        broad = self.broad_pivot_probability and rng.random() < self.broad_pivot_probability
        delta = rng.uniform(-pi, pi) if broad else rng.normal(scale=self.step_radians)
        changed = wrap_angle(angle + float(delta))
        return replace(angles, **{kind: (*vector[:index], changed, *vector[index + 1 :])})

    def reflect_segment(self, angles: Torsions, start: int, stop: int) -> Torsions:
        """An involution on the torsion torus with unit absolute Jacobian."""
        if not 0 <= start < stop <= self.size:
            raise ValueError("Segment bounds must select at least one residue")
        return self._reflect(angles, start, ((SEGMENT_PHI_SUM, SEGMENT_PSI_SUM),) * (stop - start))

    def reflect_hairpin(self, angles: Torsions, start: int, arm: int) -> Torsions:
        """Reflect one sequence-admissible full arm/turn/arm window reversibly."""
        if (start, arm) not in self.hairpin_windows:
            raise ValueError("Hairpin reflection requires an enabled, eligible sequence window")
        sums = (HAIRPIN_STRAND,) * arm + HAIRPIN_TURN + (HAIRPIN_STRAND,) * arm
        return self._reflect(angles, start, sums)

    def _reflect(
        self, angles: Torsions, start: int, sums: tuple[tuple[float, float], ...]
    ) -> Torsions:
        phi, psi = list(angles.phi), list(angles.psi)
        for index, (phi_sum, psi_sum) in enumerate(sums, start=start):
            if index in self.phi_sites:
                angle = phi[index]
                if angle is None or not isfinite(angle):
                    raise ValueError("An active phi must be a finite torsion")
                phi[index] = wrap_angle(phi_sum - angle)
            if index < self.size - 1:
                angle = psi[index]
                if angle is None or not isfinite(angle):
                    raise ValueError("An active psi must be a finite torsion")
                psi[index] = wrap_angle(psi_sum - angle)
        return replace(angles, phi=tuple(phi), psi=tuple(psi))
