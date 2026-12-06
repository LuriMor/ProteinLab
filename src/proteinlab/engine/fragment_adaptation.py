"""Learn local donor preferences from other survivors in a fragment beam."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import pi

import numpy as np
from numpy.random import Generator

from proteinlab.engine.fragment_library import FragmentLibrary, FragmentPlacement
from proteinlab.engine.geometry import BackboneModel, Torsions

ADAPTIVE_FRAGMENT_FRACTION = 0.5


@dataclass(frozen=True, slots=True)
class _WindowDonors:
    placements: tuple[FragmentPlacement, ...]
    phi_sites: tuple[int, ...]
    psi_sites: tuple[int, ...]
    angles: np.ndarray

    def active_angles(self, torsions: Torsions) -> tuple[float, ...]:
        return (
            *(torsions.phi[i] for i in self.phi_sites),
            *(torsions.psi[i] for i in self.psi_sites),
        )


class EliteFragmentSampler:
    """Vote for empirical fragments near other elites' current local conformations."""

    def __init__(
        self, sequence: str, library: FragmentLibrary, placements: Iterable[FragmentPlacement]
    ):
        self.library = library
        grouped: dict[tuple[int, int], list[FragmentPlacement]] = {}
        for placement in placements:
            grouped.setdefault(self._window(placement), []).append(placement)
        self.windows = {}
        for (start, length), options in grouped.items():
            stop = start + length
            phi = tuple(i for i in range(max(1, start), stop) if sequence[i] != "P")
            psi = tuple(range(start, min(stop, len(sequence) - 1)))
            fragments = [library.fragments[option.fragment_index] for option in options]
            angles = np.asarray(
                [
                    (
                        *(donor.phi_radians[i - start] for i in phi),
                        *(donor.psi_radians[i - start] for i in psi),
                    )
                    for donor in fragments
                ]
            )
            self.windows[start, length] = _WindowDonors(tuple(options), phi, psi, angles)

    def _window(self, placement: FragmentPlacement) -> tuple[int, int]:
        return placement.start, len(self.library.fragments[placement.fragment_index].sequence)

    def propose(
        self,
        ordinary: FragmentPlacement,
        parent: BackboneModel,
        survivors: Iterable[BackboneModel],
        rng: Generator,
    ) -> FragmentPlacement | None:
        """Return a draw from the empirical votes, or fall back to the ordinary draw."""
        if rng.random() >= ADAPTIVE_FRAGMENT_FRACTION:
            return None
        window = self.windows[self._window(ordinary)]
        recipient = np.asarray(window.active_angles(parent.torsions))
        peers = [window.active_angles(model.torsions) for model in survivors if model is not parent]
        if not peers or recipient.size == 0 or len(window.placements) < 2:
            return None
        differences = (np.asarray(peers)[:, None, :] - window.angles + pi) % (2 * pi) - pi
        closest = np.argmin(np.sum(differences**2, axis=-1), axis=1)
        recipient_differences = (window.angles[closest] - recipient + pi) % (2 * pi) - pi
        votes = closest[np.any(np.abs(recipient_differences) > 1e-12, axis=1)]
        if votes.size:
            return window.placements[int(votes[int(rng.integers(votes.size))])]
        return None
